"""Independently verify the recorded metrics, masks, gate failures and costs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from mlops.drift import drift, psi, shift, verdict
from mlops.monitoring import LOG, SCHEMA
from mlops.pipeline_gates import data_gate, model_gate, output_gate
from src.operations_report import REPORT
from src.release_run import MARK
from src.serving import load_release


def check_logs(log):
    traffic = log.split("PYTHONPATH=. python scripts/partE_monitor.py\n")[1].split("exit status")[0]
    lines = traffic.strip().splitlines()
    summary = json.loads(lines[0])
    assert len(lines) == 21
    samples = [json.loads(r) for r in lines[1:]]
    assert summary["requests"] == 200 and summary["errors"] == 0 and summary["window"] == 100
    assert summary["p50"] <= summary["p95"] <= summary["p99"]
    for record in samples:
        assert set(record) == SCHEMA and record["status"] == 200
        assert type(record["prediction"]) in (int, float)
    # Locate this batch even if the user has tested more requests since release.
    if LOG.exists():
        raw = LOG.read_text().splitlines()
        hits = [i for i, line in enumerate(raw) if line == lines[1]]
        if hits:
            events = [json.loads(r) for r in raw[hits[-1]:hits[-1]+200]]
            assert len(events) == 200 and events[:20] == samples
            np.testing.assert_allclose(np.percentile([r["latency_ms"] for r in events], [50, 95, 99]),
                                       [summary[k] for k in ("p50", "p95", "p99")])
            flags = [r["prediction"] for r in events if r["endpoint"] == "/predict/cancel-risk"]
            assert len(flags) == 120 and np.mean(flags[-100:]) == summary["flag_share"]
    print("PASS | 200 requests, counter, gauge, percentiles and 20 log samples")


def check():
    report = REPORT.read_text()
    log = Path("docs/verification_log.md").read_text().split(MARK)[-1]
    assert "{{" not in report and "API checks passed" in log and "GET /health | 200" in log
    assert "FAIL | data" in log and "exit status 1" in log and "constant input items" in log
    check_logs(log)
    models, info = load_release()
    train, test = [pd.read_csv(f"data/{s}.csv") for s in ["train", "test"]]
    prob = models["cancel"].predict_proba(test)[:, 1]
    eta = models["eta"].predict(test)
    flags = (prob >= info["threshold"]).astype(int)
    for name, fitted in models.items():
        freq = fitted.steps[0][1].kw_args["freq_counts"]
        assert freq == train.restaurant_id.value_counts().to_dict()
        assert fitted.steps[-1][1].n_features_in_ == info[name]["width"]
    assert data_gate(train, models, info)[0]
    assert not data_gate(train.assign(items=1), models, info)[0]
    assert not data_gate(train, models, info, minimum=0.5)[0]
    assert model_gate(train, test, eta, prob)[0] and output_gate(eta, flags)[0]
    broken = prob.copy()
    broken[0] = np.nan
    assert not model_gate(train, test, eta, broken)[0]
    assert not output_gate(np.array([0]), np.array([1]))[0]
    assert not output_gate(np.array([1]), np.array([2]))[0]
    print("PASS | Both feature counts, stored frequencies and negative gate cases")
    original, shifted, perturbed = drift(train, test)
    pd.testing.assert_frame_equal(perturbed, shift(test))
    pd.testing.assert_frame_equal(test, pd.read_csv("data/test.csv"))
    assert np.isclose(psi([5, 5], [2, 8]), 0.3 * np.log(4))
    assert verdict(0.1) == verdict(0.2) == "monitor"
    for row in original + shifted:
        assert f"{row[5]:.6f}" in report
    print("PASS | Both drift comparisons, deterministic shift, bins and PSI cutoffs")
    rates, tprs = [], []
    for city in sorted(test.city.unique()):
        subset = test.city == city
        positive = subset & test.cancelled.eq(1)
        negative = subset & test.cancelled.eq(0)
        rates.append(flags[subset].mean())
        tprs.append(flags[positive].mean())
        row = [rates[-1], tprs[-1], flags[negative].mean(), test.cancelled[subset & (flags == 1)].mean()]
        assert " | ".join(f"{v:.6f}" for v in row) in report
    assert len(rates) == 5
    for value in [np.ptp(rates), np.ptp(tprs), min(rates) / max(rates)]:
        assert f"{value:.6f}" in report
    sweep = pd.read_csv("experiments/cancel_cost_sweep.csv")
    best = sweep.loc[sweep.inr_per_1000.idxmin()]
    assert best.threshold == info["threshold"]
    allowed = (sweep.TP + sweep.FP) <= (best.TP + best.FP) // 4
    assert sweep.loc[allowed & (sweep.threshold > best.threshold), "threshold"].min() == info["call_threshold"]
    cutpoints = [info["threshold"], info["call_threshold"]]
    counts = np.bincount(np.digitize(prob, cutpoints), minlength=3)
    assert counts.sum() == len(test)
    assert all(f"{1000 * c / len(test):.3f}" in report for c in counts)
    print("PASS | Five cities, three disparity measures and three training-derived bands")
    for name in ["orders", "restaurants", "customers", "interactions", "tickets", "anomaly_truth"]:
        for col in pd.read_csv(f"data/{name}.csv", nrows=0).columns:
            assert f"| {name}.csv | {col} |" in report
    for name in ["help_center", "golden_set"]:
        for item in json.loads(Path(f"data/{name}.json").read_text()):
            assert all(f"| {name}.json | {key} |" in report for key in item)
    for name in ("eta", "cancel_risk"):
        card = Path(f"docs/model_card_{name}.md").read_text()
        assert "{{" not in card and all(city in card for city in test.city.unique())
        if name == "cancel_risk":
            assert f"{average_precision_score(test.cancelled, prob):.6f}" in card
    assert Path("docs/decisions.md").read_text().count("### Decision") >= 3
    print("PASS | Privacy inventory, model cards, decisions and risk register")
    print("Part E checks passed")


if __name__ == "__main__":
    check()
