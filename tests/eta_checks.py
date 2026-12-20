"""Verify the saved ETA pipeline, selection rule and experiment log without retuning."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from src.cleaning import DATA
from src.eta import LOG, MODEL, TRAIN, check_log, sha256
from src.eta_report import REPORT
from src.eta_search import ESTIMATORS, FIXED, GRIDS, LINEAR, TARGET, eta_pipeline
from src.features import (
    CATEGORICAL, NUMERIC, ORDER_INPUTS, build_features, eta_validation_split,
)


def feature_checks(train, saved, counts):
    first = saved.steps[0][1]
    assert isinstance(first, FunctionTransformer) and first.func is build_features
    assert first.kw_args["freq_counts"] == counts
    example = train.iloc[:4].copy()
    example["order_ts"] = [f"2026-02-12 {h}:30" for h in (18, 19, 21, 22)]
    example["distance_km"] = [2.99, 3, 7, np.nan]
    example.loc[example.index[-1], "restaurant_id"] = max(counts) + 1
    out = first.transform(example)
    assert out.index.equals(example.index)
    assert list(out) == NUMERIC + CATEGORICAL
    assert out["hour"].tolist() == [18, 19, 21, 22]
    assert out["peak_hour"].tolist() == [0, 1, 1, 0]
    assert out["distance_band"].tolist() == ["short", "medium", "long", "distance missing"]
    np.testing.assert_allclose(out["hour_sin"] ** 2 + out["hour_cos"] ** 2, 1, rtol=0, atol=1e-12)
    assert out["restaurant_frequency"].iloc[-1] == 0
    assert out["restaurant_frequency"].iloc[0] == counts[example["restaurant_id"].iloc[0]]
    assert out["promo_items"].equals(example["promo_used"] * example["items"])
    assert np.isfinite(saved.predict(example[ORDER_INPUTS])).all()

    # A request is allowed to omit every excluded column, including both outcomes.
    excluded = ["order_id", "customer_id", "cancelled", "refund_issued", "delivery_time_min",
                "prep_time_min", "rider_load", "is_value_outlier"]
    assert set(train.columns) - set(ORDER_INPUTS) == set(excluded)
    altered = example.copy()
    altered[excluded] = -999
    pd.testing.assert_frame_equal(first.transform(altered), out)
    np.testing.assert_allclose(saved.predict(altered), saved.predict(example[ORDER_INPUTS]),
                               atol=1e-9, rtol=0)
    print("PASS | Checkout inputs, peak hours, bin edges, missing distance and stored frequencies")


def search_checks(log):
    check_log(log, sha256(TRAIN))
    candidates = log[~log.run_id.isin(["FINAL", "XGB_STOP"])]
    assert set(candidates.model) == set(ESTIMATORS)
    assert log.run_id.eq("XGB_STOP").sum() == 1
    for name in ESTIMATORS:
        params = candidates.loc[candidates.model.eq(name), "params_json"].map(json.loads)
        assert not candidates.loc[candidates.model.eq(name), "params_json"].duplicated().any()
        if name == "kNN":
            assert sorted(p["n_neighbors"] for p in params) == list(range(3, 32, 2))
        elif name in ("Ridge", "Lasso", "ElasticNet"):
            alphas = sorted(p["alpha"] for p in params)
            gaps = np.diff(np.log10(alphas))
            assert len(alphas) >= 8 and np.allclose(gaps, gaps[0])
            assert np.allclose(alphas, GRIDS[name]["alpha"])
        elif name == "XGBoost":
            assert len(params) >= 20 and "early_stopping_rounds" not in FIXED[name]
        else:
            assert len(params) == 1
    assert (candidates.cv_rmse_mean > 0).all() and (candidates.cv_rmse_std >= 0).all()
    # Prove the checks reject contaminated logs without touching the CSV.
    corruptions = [(0, "test_rmse", 10.0), (1, "data_version", "old"),
                   (len(log) - 1, "val_rmse", -1.0), (len(log) - 1, "run_id", "other")]
    for index, column, bad_value in corruptions:
        copy = log.copy()
        copy.loc[index, column] = bad_value
        try:
            check_log(copy, sha256(TRAIN))
        except AssertionError:
            continue
        raise AssertionError(f"An invalid {column} escaped the log checks")
    print(f"PASS | {len(candidates)} distinct candidates, one stopping diagnostic and one FINAL row")
    print("PASS | Rejected four invalid log copies")


def refit_check(train, counts, final):
    """Reproduce the pre-refit score without accessing any held-out targets."""
    fit, val = eta_validation_split(train)
    pipeline = eta_pipeline(final.model, json.loads(final.params_json), counts)
    pipeline.fit(fit[ORDER_INPUTS], fit[TARGET])
    predicted = pipeline.predict(val[ORDER_INPUTS])
    score = root_mean_squared_error(val[TARGET], predicted)
    np.testing.assert_allclose(score, final.val_rmse, rtol=0, atol=1e-8)
    numeric = pipeline.named_steps["preprocess"].named_transformers_["numeric"]
    medians = build_features(fit, counts)[NUMERIC].median().to_numpy()
    np.testing.assert_allclose(numeric.named_steps["impute"].statistics_, medians)
    print(f"PASS | Winning configuration reproduced validation RMSE {score:.6f} with inner-fit medians")


def artifact_check(train, counts, final):
    report = REPORT.read_text(encoding="utf-8")
    assert "{{" not in report, "Run scripts/partB_eta.py to populate the audit"
    assert sha256(MODEL) in report and sha256(TRAIN) in report
    assert 0 < MODEL.stat().st_size < 25_000_000
    # Load only an artifact you generated locally. A digest checks file integrity, not trust.
    saved = joblib.load(MODEL)
    assert isinstance(saved.named_steps["model"], ESTIMATORS[final.model])
    for key, value in json.loads(final.params_json).items():
        assert saved.named_steps["model"].get_params()[key] == value
    feature_checks(train, saved, counts)
    prep = saved.named_steps["preprocess"]
    encoder = prep.named_transformers_["categorical"].named_steps["encode"]
    assert encoder.handle_unknown == "ignore"
    assert encoder.drop == ("first" if final.model in LINEAR else None)
    design = saved[:-1].transform(train[ORDER_INPUTS])
    assert np.isfinite(design).all()
    assert len(prep.get_feature_names_out()) == design.shape[1]
    if final.model in LINEAR:
        rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(design)), design]))
        assert rank == design.shape[1] + 1
        print(f"PASS | Saved design rank {rank} of {design.shape[1] + 1} including intercept")

    five = pd.read_csv(DATA / "test.csv", usecols=ORDER_INPUTS, nrows=5)
    predictions = saved.predict(five)
    assert predictions.shape == (5,) and np.isfinite(predictions).all()
    assert ", ".join(f"{x:.6f}" for x in predictions) in report
    single = np.array([saved.predict(five.iloc[[i]])[0] for i in range(5)])
    np.testing.assert_allclose(predictions, single, atol=1e-9, rtol=0)
    assert all(f"{final[key]:.6f}" in report for key in ["test_rmse", "test_mae", "test_r2"])
    print("PASS | Model size, both SHA-256 digests, report metrics and five single-row predictions")


def main():
    log = pd.read_csv(LOG, float_precision="round_trip")
    train = pd.read_csv(TRAIN)
    counts = train["restaurant_id"].value_counts().to_dict()
    with threadpool_limits(limits=1):
        search_checks(log)
        refit_check(train, counts, log.iloc[-1])
        artifact_check(train, counts, log.iloc[-1])
    print("ETA checks passed")


if __name__ == "__main__":
    main()
