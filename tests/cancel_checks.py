"""Check the saved Stage 2 results after running scripts/partB_cancel.py."""

import json

import joblib
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from src.cancel import (
    BOOST, CANDIDATES, COST_FILE, FOLDS_FILE, FOREST, MODEL_FILE, RESAMPLED, RULE_FILE,
    digest, fitted, make_pipeline, probabilities, rank_models,
)
from src.cancel_explain import explain
from src.cancel_metrics import classification_metrics, cost_at
from src.cancel_report import REPORT, comparison_text
from src.cleaning import DATA
from src.features import ORDER_INPUTS, build_features
from src.reporting import markdown_table


def check_folds(train, rule, report):
    rows = pd.read_csv(FOLDS_FILE, float_precision="round_trip")
    assert len(rows) == 25 and rows[["fold", "model"]].drop_duplicates().shape[0] == 25
    ranked = rank_models(rows)
    assert markdown_table(ranked) in report and comparison_text(ranked) in report
    best = rows.groupby("model").pr_auc.mean().max()
    assert ranked.model.iloc[0] == rule["model"] and abs(ranked.pr_auc.iloc[0] - best) < 1e-12
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.full(len(train), np.nan)
    for fold, (i, j) in enumerate(cv.split(train, train.cancelled), start=1):
        fit, valid = train.iloc[i], train.iloc[j]
        records = rows.loc[rows.fold == fold].set_index("model")
        assert set(records.index) == set(CANDIDATES)
        n_pos = int(fit.cancelled.sum())
        assert (records.n_fit == len(fit)).all() and (records.fit_pos == n_pos).all()
        assert (records.n_valid == len(valid)).all()
        assert (records.valid_pos == valid.cancelled.sum()).all()
        assert records.loc[RESAMPLED, "synthetic_fit"] == len(fit) - 2 * n_pos
        assert records.drop(RESAMPLED).synthetic_fit.eq(0).all()
        assert abs(records.loc[BOOST, "scale_pos_weight"] - (len(fit)-n_pos) / n_pos) < 1e-12
        sampler = make_pipeline(RESAMPLED, fit)
        assert isinstance(sampler, SamplingPipeline)
        assert list(sampler.named_steps) == ["features", "preprocess", "smote", "model"]
        # Repeat just the winning configuration to recover its held-out scores independently.
        repeated = fitted(rule["model"], fit)
        assert repeated.steps[0][1].kw_args["freq_counts"] == fit.restaurant_id.value_counts().to_dict()
        assert np.isnan(oof[j]).all()
        oof[j] = probabilities(repeated, valid)
        ap = average_precision_score(valid.cancelled, oof[j])
        assert abs(ap - records.loc[rule["model"], "pr_auc"]) < 1e-10
    assert np.isfinite(oof).all()
    print("PASS | 25 fold results, training-only sampling, winner and five repeated validation scores")
    return oof


def check_sweep(y, scores, rule, report):
    sweep = pd.read_csv(COST_FILE, float_precision="round_trip")
    assert len(sweep) == 91 and markdown_table(sweep) in report
    assert rule["false_negative_inr"] == 120 and rule["false_positive_inr"] == 15
    assert rule["comparison"] == ">=" and rule["positive_class"] == 1
    for index, row in enumerate(sweep.itertuples(index=False), start=5):
        assert row.threshold == index / 100
        cm = confusion_matrix(y, scores >= row.threshold, labels=[0, 1])
        np.testing.assert_array_equal(cm.ravel(), [row.TN, row.FP, row.FN, row.TP])
        expected = 120 * cm[1, 0] + 15 * cm[0, 1]
        assert expected == row.cost_inr
        assert abs(1000 * expected / len(y) - row.inr_per_1000) <= 1e-9
    best = sweep.loc[sweep.cost_inr == sweep.cost_inr.min()].threshold.min()
    assert best == rule["threshold"]
    assert cost_at([1, 0], [0.5, 0.5], 0.5)["cost_inr"] == 15
    metrics, _ = classification_metrics([0, 1], [0, 0])
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 0
    print(f"PASS | Rebuilt all 91 out-of-fold costs and confirmed threshold {best:.2f}")


def check_pipeline(train, test, rule, report):
    assert MODEL_FILE.stat().st_size < 25_000_000
    for path, field in [(MODEL_FILE, "model"), (DATA / "train.csv", "train"),
                        (DATA / "restaurants.csv", "catalogue")]:
        assert digest(path) == rule[field + "_sha256"] and digest(path) in report
    pipe = joblib.load(MODEL_FILE)
    first = pipe.steps[0][1]
    assert isinstance(first, FunctionTransformer) and first.func is build_features
    assert first.kw_args == {"freq_counts": train.restaurant_id.value_counts().to_dict()}
    assert list(pipe.named_steps) == ["features", "preprocess", "model"]
    categoricals = pipe.named_steps["preprocess"].named_transformers_["categorical"]
    drop = None if rule["model"] in (FOREST, BOOST) else "first"
    assert categoricals.named_steps["encode"].drop == drop
    excluded = ["refund_issued", "delivery_time_min", "cancelled", "prep_time_min",
                "rider_load", "is_value_outlier", "order_id", "customer_id"]
    assert set(ORDER_INPUTS).isdisjoint(excluded)
    sample = test.head().copy()
    sample[excluded] = -999
    scores = probabilities(pipe, test)
    np.testing.assert_allclose(pipe.predict_proba(sample)[:, 1], scores[:5], atol=1e-9, rtol=0)
    for i in range(5):
        assert abs(probabilities(pipe, test.iloc[[i]])[0] - scores[i]) <= 1e-9
    costs = pd.DataFrame([
        {"Rule": label, **cost_at(test.cancelled, scores, t)}
        for label, t in (("Locked", rule["threshold"]), ("Default", 0.5))
    ])
    assert markdown_table(costs) in report
    assert f"**{average_precision_score(test.cancelled, scores):.6f}**" in report
    print("PASS | File hashes, size, frozen counts, excluded inputs, single-row scores and both test costs")
    return pipe


def main():
    report = REPORT.read_text(encoding="utf-8")
    assert "{{" not in report, "Run scripts/partB_cancel.py before checking the report."
    for task in range(9, 17):
        assert f"## {task}. " in report
    rule = json.loads(RULE_FILE.read_text(encoding="utf-8"))
    assert rule["seed"] == 42
    train = pd.read_csv(DATA / "train.csv")
    oof = check_folds(train, rule, report)
    check_sweep(train.cancelled, oof, rule, report)
    test = pd.read_csv(DATA / "test.csv")
    assert set(train.order_id).isdisjoint(test.order_id)
    pipe = check_pipeline(train, test, rule, report)
    boost = pipe if rule["model"] == BOOST else fitted(BOOST, train)
    importance, cases, effects, _ = explain(boost, test)
    assert [len(importance), len(cases), len(effects)] == [5, 3, 9]
    assert all(markdown_table(frame) in report for frame in (importance, cases, effects))
    print("PASS | Global top five, three XGBoost margins and nine signed local contributions")
    print("Cancellation checks passed")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
