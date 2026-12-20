"""ETA model comparisons using only the Part A training split."""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.cleaning import SEED
from src.features import ORDER_INPUTS, eta_validation_split, preprocessing

TARGET = "delivery_time_min"
SCORING = "neg_root_mean_squared_error"
LINEAR = ["LinearRegression", "Ridge", "Lasso", "ElasticNet"]
ESTIMATORS = {
    "LinearRegression": LinearRegression, "kNN": KNeighborsRegressor,
    "Ridge": Ridge, "Lasso": Lasso, "ElasticNet": ElasticNet,
    "RandomForest": RandomForestRegressor, "XGBoost": XGBRegressor,
}
# Only non-default arguments need to be stored alongside the tuned parameters.
FIXED = {
    "LinearRegression": {},
    "kNN": {"algorithm": "brute", "n_jobs": 1},
    "Ridge": {"random_state": SEED},
    "Lasso": {"max_iter": 10000, "random_state": SEED},
    "ElasticNet": {"l1_ratio": 0.5, "max_iter": 10000, "random_state": SEED},
    "RandomForest": {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 8,
                     "oob_score": True, "random_state": SEED, "n_jobs": 1},
    "XGBoost": {"objective": "reg:squarederror", "tree_method": "hist", "eval_metric": "rmse",
                "random_state": SEED, "n_jobs": 1},
}
GRIDS = {
    "LinearRegression": {},
    "kNN": {"n_neighbors": list(range(3, 32, 2))},
    "Ridge": {"alpha": np.logspace(-3, 3, 9).tolist()},
    "Lasso": {"alpha": np.logspace(-4, 0, 9).tolist()},
    "ElasticNet": {"alpha": np.logspace(-4, 0, 9).tolist()},
    "RandomForest": {},
    "XGBoost": {"max_depth": [2, 3, 4, 5], "n_estimators": [80, 140, 220],
                "learning_rate": [0.04, 0.08, 0.12], "min_child_weight": [1, 5, 10],
                "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0]},
}


@dataclass
class SearchResult:
    runs: pd.DataFrame
    winner: str
    family_best: dict
    forest: dict
    stopping: dict
    fit_size: int
    val_size: int


def eta_pipeline(name, params, counts):
    """Reconstruct a candidate from the explicit parameters in the log."""
    assert "early_stopping_rounds" not in params
    steps = preprocessing(counts, drop_first=name in LINEAR)
    return Pipeline(steps + [("model", ESTIMATORS[name](**params))])


def cv_candidates(name, inputs, target, counts, folds):
    """Return one mean and population SD per configuration, including defaults."""
    pipeline = eta_pipeline(name, FIXED[name], counts)
    space = {f"model__{k}": values for k, values in GRIDS[name].items()}
    options = dict(scoring=SCORING, cv=folds, refit=False, n_jobs=1, error_score="raise")
    if name == "XGBoost":
        search = RandomizedSearchCV(pipeline, space, n_iter=20, random_state=SEED, **options)
    else:
        search = GridSearchCV(pipeline, space, **options)
    result = search.fit(inputs, target).cv_results_
    for i, selected in enumerate(result["params"]):
        params = FIXED[name] | {k.removeprefix("model__"): v for k, v in selected.items()}
        yield params, -result["mean_test_score"][i], result["std_test_score"][i]


def forest_diagnostics(pipeline, val_x, val_y, prediction):
    """Compare both importances on the same encoded columns."""
    forest = pipeline.named_steps["model"]
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    transformed = pipeline[:-1].transform(val_x)
    importance = permutation_importance(
        forest, transformed, val_y, scoring=SCORING, n_repeats=5, random_state=SEED, n_jobs=1
    )
    impurity = pd.Series(forest.feature_importances_, index=names).nlargest(5)
    permutation = pd.Series(importance.importances_mean, index=names).nlargest(5)
    ranking = pd.DataFrame({
        "Impurity feature": impurity.index, "Impurity share": impurity.values,
        "Permutation feature": permutation.index, "RMSE increase (min)": permutation.values,
    })
    return {"oob": forest.oob_score_, "validation": r2_score(val_y, prediction), "ranking": ranking}


def early_stop_check(fit_x, fit_y, val_x, val_y, counts):
    """One dedicated holdout fit. The search estimators never receive an eval_set."""
    transforms = Pipeline(preprocessing(counts, drop_first=False))
    x_fit = transforms.fit_transform(fit_x, fit_y)
    x_val = transforms.transform(val_x)
    params = FIXED["XGBoost"] | {"max_depth": 3, "learning_rate": 0.06, "n_estimators": 1200}
    model = XGBRegressor(**params, early_stopping_rounds=30)
    model.fit(x_fit, fit_y, eval_set=[(x_val, val_y)], verbose=False)
    rmse = root_mean_squared_error(val_y, model.predict(x_val))
    assert np.isclose(rmse, model.best_score, atol=1e-5, rtol=0)
    return {"best_iteration": model.best_iteration, "rounds": model.best_iteration + 1,
            "trained": model.get_booster().num_boosted_rounds(), "rmse": rmse, "params": params}


def run_search(train, counts):
    """Evaluate every candidate on fixed folds and the same secondary holdout."""
    fit, val = eta_validation_split(train)
    assert set(fit.order_id).isdisjoint(val.order_id)
    x, y = train[ORDER_INPUTS], train[TARGET]
    fit_x, fit_y = fit[ORDER_INPUTS], fit[TARGET]
    val_x, val_y = val[ORDER_INPUTS], val[TARGET]
    folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(x))
    rows = []
    print(f"Inner ETA fit={len(fit)}, validation={len(val)}", flush=True)
    for name in ESTIMATORS:
        print(f"Evaluating {name}", flush=True)
        for params, mean, sd in cv_candidates(name, x, y, counts, folds):
            pipeline = eta_pipeline(name, params, counts).fit(fit_x, fit_y)
            predictions = pipeline.predict(val_x)
            if name == "RandomForest":
                forest = forest_diagnostics(pipeline, val_x, val_y, predictions)
            method = "RandomizedSearchCV" if name == "XGBoost" else "GridSearchCV"
            rows.append({
                "run_id": f"ETA{len(rows) + 1:03d}", "model": name,
                "params_json": json.dumps(params, sort_keys=True, allow_nan=False),
                "cv_rmse_mean": mean, "cv_rmse_std": sd,
                "val_rmse": root_mean_squared_error(val_y, predictions),
                "notes": method if GRIDS[name] else "Fixed configuration",
            })

    # Freeze choices by CV only. The XGBoost stopping diagnostic cannot change them.
    candidates = pd.DataFrame(rows).set_index("run_id")
    assert np.isfinite(candidates[["cv_rmse_mean", "cv_rmse_std", "val_rmse"]]).all().all()
    best = candidates.groupby("model", sort=False)["cv_rmse_mean"].idxmin().to_dict()
    winner = candidates["cv_rmse_mean"].idxmin()
    print(f"CV winner locked: {winner} ({candidates.loc[winner, 'model']})", flush=True)

    stopping = early_stop_check(fit_x, fit_y, val_x, val_y, counts)
    # Only the frozen tree count goes through CV. It is descriptive because the
    # validation rows used to choose this count also occur in the five folds.
    fixed = stopping["params"] | {"n_estimators": stopping["rounds"]}
    check = eta_pipeline("XGBoost", fixed, counts)
    scores = -cross_val_score(check, x, y, cv=folds, scoring=SCORING, error_score="raise")
    rows.append({
        "run_id": "XGB_STOP", "model": "XGBoost", "params_json": json.dumps(fixed, sort_keys=True),
        "cv_rmse_mean": scores.mean(), "cv_rmse_std": scores.std(), "val_rmse": stopping["rmse"],
        "notes": (f"Diagnostic only. Cap 1200, patience 30, best iteration {stopping['best_iteration']}. "
                  "CV used the frozen tree count without stopping. Excluded from selection."),
    })
    return SearchResult(pd.DataFrame(rows).set_index("run_id"), winner, best, forest,
                        stopping, len(fit), len(val))
