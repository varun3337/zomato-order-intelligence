"""Select a cancellation classifier and a confirmation threshold using training rows only."""

from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.cancel_metrics import FN_COST, FP_COST, check_probabilities, cost_sweep, fold_metrics
from src.cleaning import DATA, SEED
from src.features import ORDER_INPUTS, build_features, preprocessing

MODEL_FILE = Path("models/cancel_pipeline.joblib")
RULE_FILE = Path("models/cancel_threshold.json")
FOLDS_FILE = Path("experiments/cancel_cv_folds.csv")
COST_FILE = Path("experiments/cancel_cost_sweep.csv")
LOGISTIC = "Logistic"
BALANCED = "Weighted logistic"
RESAMPLED = "SMOTE + logistic"
FOREST = "Weighted forest"
BOOST = "XGBoost"
CANDIDATES = (LOGISTIC, BALANCED, RESAMPLED, FOREST, BOOST)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def make_pipeline(name, fit):
    """Give each fit its own counts, encoders, missing-value rules and estimator."""
    counts = fit.restaurant_id.value_counts().to_dict()
    steps = preprocessing(counts, drop_first=name in (LOGISTIC, BALANCED, RESAMPLED))
    if name == RESAMPLED:
        return SamplingPipeline(steps + [
            ("smote", SMOTE(random_state=SEED)),
            ("model", LogisticRegression(random_state=SEED)),
        ])
    if name == LOGISTIC:
        estimator = LogisticRegression(random_state=SEED)
    elif name == BALANCED:
        estimator = LogisticRegression(class_weight="balanced", random_state=SEED)
    elif name == FOREST:
        estimator = RandomForestClassifier(
            class_weight="balanced", n_estimators=100, max_depth=12,
            min_samples_leaf=8, random_state=SEED, n_jobs=1,
        )
    elif name == BOOST:
        y = fit.cancelled
        ratio = float((y == 0).sum() / (y == 1).sum())
        estimator = XGBClassifier(
            scale_pos_weight=ratio, n_estimators=140, max_depth=2, learning_rate=0.055,
            min_child_weight=10, reg_lambda=3, subsample=0.9, tree_method="hist",
            eval_metric="logloss", random_state=SEED, n_jobs=1,
        )
    else:
        raise ValueError(name)
    return Pipeline(steps + [("model", estimator)])


def fitted(name, fit):
    model = make_pipeline(name, fit)
    model.fit(fit[ORDER_INPUTS], fit.cancelled)
    assert list(model.classes_) == [0, 1]
    return model


def probabilities(model, orders):
    scores = model.predict_proba(orders[ORDER_INPUTS])[:, 1]
    assert len(scores) == len(orders)
    return check_probabilities(scores)


def compare(train):
    """Generate one held-out score per training order and method."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(cv.split(train, train.cancelled))
    oof = {name: np.full(len(train), np.nan) for name in CANDIDATES}
    rows = []
    for fold, (i, j) in enumerate(folds, start=1):
        fit, valid = train.iloc[i], train.iloc[j]
        assert set(fit.order_id).isdisjoint(valid.order_id)
        positive = int(fit.cancelled.sum())
        negative = len(fit) - positive
        for name in CANDIDATES:
            model = fitted(name, fit)
            synthetic, weight = 0, None
            if name == RESAMPLED:
                sampler = model.named_steps["smote"]
                synthetic = int(sampler.sampling_strategy_[1])
                assert synthetic == negative - positive
            if name == BOOST:
                weight = model.named_steps["model"].scale_pos_weight
                assert weight == negative / positive
            scores = probabilities(model, valid)
            assert np.isnan(oof[name][j]).all()
            oof[name][j] = scores
            rows.append({
                "fold": fold, "model": name, "n_fit": len(fit), "fit_pos": positive,
                "n_valid": len(valid), "valid_pos": int(valid.cancelled.sum()),
                "synthetic_fit": synthetic, "scale_pos_weight": weight,
                **fold_metrics(valid.cancelled, scores),
            })
    for scores in oof.values():
        check_probabilities(scores)
    return pd.DataFrame(rows), oof


def rank_models(folds):
    """Average precision is our stepwise estimate of area under the PR curve."""
    groups = folds.groupby("model", sort=False)
    means = groups[["precision", "recall", "f1", "pr_auc", "roc_auc"]].mean()
    means["pr_auc_sd"] = groups["pr_auc"].std(ddof=0)
    assert len(means) == 5 and (groups.size() == 5).all()
    return means.sort_values("pr_auc", ascending=False, kind="stable").reset_index()


def select_and_save(train):
    """This function has no access to held-out labels or scores."""
    assert train.order_id.is_unique and set(train.cancelled.unique()) == {0, 1}
    folds, oof = compare(train)
    ranking = rank_models(folds)
    winner = ranking.iloc[0].model
    sweep, threshold = cost_sweep(train.cancelled, oof[winner])
    model = fitted(winner, train)
    # A fitted sampler has no role in inference. Keep the fitted steps around it.
    if winner == RESAMPLED:
        model = Pipeline(model.steps[:2] + model.steps[-1:])
    assert model.steps[0][1].func is build_features
    assert model.steps[0][1].kw_args == {
        "freq_counts": train.restaurant_id.value_counts().to_dict()
    }
    MODEL_FILE.parent.mkdir(exist_ok=True)
    FOLDS_FILE.parent.mkdir(exist_ok=True)
    folds.to_csv(FOLDS_FILE, index=False)
    sweep.to_csv(COST_FILE, index=False)
    joblib.dump(model, MODEL_FILE, compress=3)
    assert 0 < MODEL_FILE.stat().st_size < 25_000_000
    restored = joblib.load(MODEL_FILE)
    np.testing.assert_allclose(probabilities(restored, train.head()),
                               probabilities(model, train.head()), atol=1e-12, rtol=0)
    rule = {
        "model": winner, "threshold": threshold, "positive_class": 1,
        "comparison": ">=", "selection": "highest mean five-fold average precision",
        "threshold_source": "training out-of-fold scores",
        "objective": "minimum INR per 1000 orders, lowest threshold on ties",
        "false_negative_inr": FN_COST, "false_positive_inr": FP_COST,
        "seed": SEED, "model_sha256": digest(MODEL_FILE),
        "train_sha256": digest(DATA / "train.csv"),
        "catalogue_sha256": digest(DATA / "restaurants.csv"),
    }
    RULE_FILE.write_text(json.dumps(rule, indent=2) + "\n", encoding="utf-8")
    return restored, rule, folds, ranking, sweep
