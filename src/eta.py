"""Refit the selected ETA model, evaluate it once and write the run ledger."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.cleaning import CITIES, DATA
from src.eta_search import LINEAR, TARGET, eta_pipeline, run_search
from src.features import BANDS, CATEGORICAL, NUMERIC, ORDER_INPUTS, build_features, distance_band

TRAIN = DATA / "train.csv"
MODEL = Path("models/eta_pipeline.joblib")
LOG = Path("experiments/experiment_log.csv")
TEST_FIELDS = ["test_rmse", "test_mae", "test_r2"]
LOG_FIELDS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean",
              "cv_rmse_std", "val_rmse", *TEST_FIELDS, "notes"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coefficient_table(pipeline):
    """Explain a numeric step in original units or a dummy relative to the dropped level."""
    columns = pipeline.named_steps["preprocess"]
    names = columns.get_feature_names_out()
    scale = columns.named_transformers_["numeric"].named_steps["scale"].scale_
    encoder = columns.named_transformers_["categorical"].named_steps["encode"]
    assert encoder.drop == "first" and encoder.handle_unknown == "ignore"
    reference = {col: cats[0] for col, cats in zip(CATEGORICAL, encoder.categories_)}
    coef = pipeline.named_steps["model"].coef_
    rows = []
    for i in np.argsort(-np.abs(coef))[:3]:
        name = names[i]
        if name in NUMERIC:
            step = f"Increase {name} by one training SD ({scale[i]:.4f} original units)"
        else:
            group = next(c for c in CATEGORICAL if name.startswith(c + "_"))
            category = name.removeprefix(group + "_")
            step = f"{group} = {category} compared with {reference[group]}"
        rows.append([name, step, f"{coef[i]:+.6f}"])
    return pd.DataFrame(rows, columns=["Feature", "Change with other columns fixed", "Minutes"]), reference


def fit_and_explain(train, counts, search):
    """Refit the four linear finalists for diagnostics and the CV winner for deployment."""
    x, y = train[ORDER_INPUTS], train[TARGET]
    winner_name = search.runs.loc[search.winner, "model"]
    names = list(LINEAR)
    if winner_name not in names:
        names.append(winner_name)
    ranks = []
    for name in names:
        run_id = search.family_best[name]
        params = json.loads(search.runs.loc[run_id, "params_json"])
        pipeline = eta_pipeline(name, params, counts).fit(x, y)
        if name in LINEAR:
            design = pipeline[:-1].transform(x)
            augmented = np.column_stack([np.ones(len(design)), design])
            rank = np.linalg.matrix_rank(augmented)
            expected = design.shape[1] + 1
            print(f"{name} rank with intercept = {rank} of {expected}", flush=True)
            assert rank == expected, f"Rank deficiency in {name}"
            ranks.append([name, rank, expected])
            search.runs.loc[run_id, "notes"] += ". Full-train rank and coefficient diagnostics."
        if name == "LinearRegression":
            coefficients, references = coefficient_table(pipeline)
        if name == "Lasso":
            features = pipeline.named_steps["preprocess"].get_feature_names_out()
            zeros = features[pipeline.named_steps["model"].coef_ == 0].tolist()
        if run_id == search.winner:
            final = pipeline
    evidence = {"ranks": pd.DataFrame(ranks, columns=["Model", "Rank", "Columns with intercept"]),
                "coefficients": coefficients, "references": references, "zeros": zeros}
    return final, evidence


def segment_table(test, residuals, labels, order):
    frame = pd.DataFrame({"group": labels, "error": residuals, "square": residuals ** 2},
                         index=test.index)
    summary = frame.groupby("group").agg(
        orders=("error", "size"), mse=("square", "mean"),
        residual_mean=("error", "mean"), residual_sd=("error", "std"),
    ).reindex(order)
    assert (summary["orders"] > 1).all() and summary["orders"].sum() == len(test)
    summary.insert(1, "rmse", np.sqrt(summary.pop("mse")))
    return summary.rename_axis("Segment").reset_index()


def evaluate_saved_model(pipeline, train, counts):
    """The only point in the training workflow that reads the held-out orders."""
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL, compress=3)
    size = MODEL.stat().st_size
    assert 0 < size < 25_000_000, f"ETA artifact is {size} bytes"

    # Load only the local file we just wrote. A joblib file can execute code.
    saved = joblib.load(MODEL)
    first = saved.steps[0][1]
    assert first.func is build_features and first.kw_args == {"freq_counts": counts}
    test = pd.read_csv(DATA / "test.csv")
    assert set(train["order_id"]).isdisjoint(test["order_id"])
    actual = test[TARGET].to_numpy()
    x = test[ORDER_INPUTS]
    predicted = saved.predict(x)
    assert np.isfinite(predicted).all()
    # Five-row smoke check reuses the same locked pipeline, without rescoring.
    np.testing.assert_allclose(predicted[:5], saved.predict(x.iloc[:5]), rtol=0, atol=1e-9)
    training_mean = train[TARGET].mean()
    baseline = root_mean_squared_error(actual, np.full(len(test), training_mean))
    metrics = {"test_rmse": root_mean_squared_error(actual, predicted),
               "test_mae": mean_absolute_error(actual, predicted),
               "test_r2": r2_score(actual, predicted)}
    residuals = actual - predicted
    by_city = segment_table(test, residuals, test["city"], CITIES)
    by_distance = segment_table(test, residuals, distance_band(test["distance_km"]), BANDS)
    assert by_distance.iloc[-1]["orders"] == test["distance_km"].isna().sum()
    return metrics, {
        "training_mean": training_mean, "baseline": baseline, "test_size": len(test),
        "residual_mean": residuals.mean(), "residual_sd": residuals.std(ddof=1),
        "cities": by_city, "bands": by_distance, "size": size, "hash": sha256(MODEL),
        "first_five": predicted[:5],
    }


def check_log(frame, digest):
    assert list(frame) == LOG_FIELDS
    assert frame["run_id"].is_unique and len(frame) >= 12
    assert len(digest) == 64 and frame["data_version"].eq(digest).all()
    assert frame.iloc[-1]["run_id"] == "FINAL"
    assert frame.iloc[:-1][TEST_FIELDS].isna().all().all()
    assert np.isfinite(frame.iloc[-1][TEST_FIELDS].astype(float)).all()
    assert np.isfinite(frame[["cv_rmse_mean", "cv_rmse_std", "val_rmse"]]).all().all()
    eligible = frame[~frame["run_id"].isin(["XGB_STOP", "FINAL"])]
    assert len(eligible[eligible["notes"].str.startswith("RandomizedSearchCV")]) >= 20
    for params in frame["params_json"]:
        assert "early_stopping_rounds" not in json.loads(params)
    best = eligible.loc[eligible["cv_rmse_mean"].idxmin()]
    for key in ["model", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]:
        assert frame.iloc[-1][key] == best[key], f"FINAL mismatch in {key}"


def save_log(search, metrics, digest):
    frame = search.runs.copy()
    frame["data_version"] = digest
    frame.loc["FINAL"] = frame.loc[search.winner]
    frame.loc["FINAL", "notes"] = f"Refit {search.winner} on all training orders. Original validation RMSE retained."
    for field in TEST_FIELDS:
        frame[field] = np.nan
        frame.loc["FINAL", field] = metrics[field]
    frame = frame.reset_index()[LOG_FIELDS]
    check_log(frame, digest)
    LOG.parent.mkdir(exist_ok=True)
    frame.to_csv(LOG, index=False)
    saved = pd.read_csv(LOG, float_precision="round_trip")
    check_log(saved, digest)
    return saved.iloc[-1]


def train_eta():
    digest = sha256(TRAIN)
    train = pd.read_csv(TRAIN)
    counts = train["restaurant_id"].value_counts().to_dict()
    search = run_search(train, counts)
    pipeline, evidence = fit_and_explain(train, counts, search)
    assert sha256(TRAIN) == digest, "Training file changed during the run"
    metrics, evaluation = evaluate_saved_model(pipeline, train, counts)
    final_row = save_log(search, metrics, digest)
    return search, evidence, evaluation, final_row
