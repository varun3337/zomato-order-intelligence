"""Detect unusual order amounts and evaluate the resulting flags by order ID."""

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest

from src.cleaning import DATA, SEED

FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
CONTAMINATIONS = (0.005, 0.01, 0.02)


def read_clean_orders():
    """Recover the complete Part A population while retaining uncapped baskets."""
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    orders = pd.concat([train, test], ignore_index=True)
    assert orders.order_id.is_unique and len(orders) == 11960
    assert orders["items"].gt(0).all() and orders["order_value_inr"].gt(0).all()
    return orders


def evaluate_flags(order_ids, flags, truth_ids):
    """Count a detection once per order and match against truth by key."""
    ids = pd.Index(order_ids)
    flagged = np.asarray(flags)
    assert ids.is_unique and ids.notna().all()
    assert flagged.shape == (len(ids),) and flagged.dtype == bool
    truth = ids.isin(truth_ids)
    tp = int((flagged & truth).sum())
    fp = int((flagged & ~truth).sum())
    fn = int((~flagged & truth).sum())
    tn = len(ids) - tp - fp - fn
    assert tp + fn == int(truth.sum()) and tp + fp == flagged.sum()
    return {"Flagged": tp + fp, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "Precision": tp / (tp + fp) if tp + fp else 0.0,
            "Recall": tp / (tp + fn) if tp + fn else 0.0,
            "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def detect(orders):
    """Task C3 uses the combined clean population for this unsupervised comparison."""
    baskets = orders[FEATURES].copy()
    medians = baskets.median()
    baskets = baskets.fillna(medians)
    assert np.isfinite(baskets.to_numpy()).all()
    values = baskets.order_value_inr
    mean, sigma = values.mean(), values.std(ddof=0)
    assert sigma > 0
    q1, q3 = values.quantile([0.25, 0.75])
    low = q1 - 1.5 * (q3 - q1)
    high = q3 + 1.5 * (q3 - q1)
    flags = {
        "Absolute z > 3": (((values - mean) / sigma).abs() > 3).to_numpy(),
        "IQR fences": (~values.between(low, high)).to_numpy(),
    }
    forest_flags = {}
    for rate in CONTAMINATIONS:
        forest = IsolationForest(n_estimators=100, contamination=rate, random_state=SEED, n_jobs=1)
        forest_flags[rate] = forest.fit_predict(baskets) == -1
    flags["Isolation Forest (0.01)"] = forest_flags[0.01]
    rules = {"mean": float(mean), "sigma": float(sigma), "low": float(low),
             "high": float(high), "medians": medians}
    return flags, forest_flags, rules


def anomaly_analysis():
    orders = read_clean_orders()
    methods, by_rate, rules = detect(orders)
    # Only the scoring step gets access to the injected IDs.
    truth = pd.read_csv(DATA / "anomaly_truth.csv").order_id
    assert truth.is_unique and len(truth) == 120 and truth.isin(orders.order_id).all()
    scores = pd.DataFrame([
        {"Detector": name, **evaluate_flags(orders.order_id, mask, truth)}
        for name, mask in methods.items()
    ])
    sensitivity = pd.DataFrame([
        {"Contamination": rate, **evaluate_flags(orders.order_id, mask, truth)}
        for rate, mask in by_rate.items()
    ])
    assert scores.iloc[2, 1:].tolist() == sensitivity.iloc[1, 1:].tolist()
    skew = pd.read_csv(DATA / "train_imputed.csv").order_value_inr.skew()
    return {"scores": scores, "sensitivity": sensitivity, "skew": float(skew),
            "total": len(orders), "truth_count": len(truth), **rules}
