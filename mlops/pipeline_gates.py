"""Run all three gates. A failed gate must stop a release."""
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import ORDER_INPUTS
from src.serving import load_release


def data_gate(train, models, info, minimum=0.05):
    reasons = []
    y = train.cancelled
    share = y.value_counts(normalize=True).min()
    if set(y) != {0, 1}:
        reasons.append("cancelled must have two binary classes")
    if share < minimum:
        reasons.append(f"minority share below {minimum:.4f}")
    for col in ORDER_INPUTS:
        if train[col].nunique(dropna=True) <= 1:
            reasons.append(f"constant input {col}")
    widths = {}
    for name, model in models.items():
        a = model.named_steps["features"].transform(train)
        b = model.named_steps["preprocess"].transform(a)
        widths[name] = b.shape[1]
        if b.shape[1] != info[name]["width"]:
            reasons.append(f"{name} feature count changed")
        if not np.isfinite(b).all():
            reasons.append(f"{name} missing or infinite after imputation")
        if (np.ptp(b, axis=0) == 0).any():
            reasons.append(f"{name} contains a constant transformed feature")
    summary = f"minority={share:.6f} minimum={minimum:.4f} widths={widths}"
    return not reasons, summary, reasons


def model_gate(train, test, eta, prob):
    reasons = []
    y = test.delivery_time_min
    baseline = root_mean_squared_error(y, np.full(len(test), train.delivery_time_min.mean()))
    rmse = root_mean_squared_error(y, eta) if np.isfinite(eta).all() else np.inf
    rate = test.cancelled.mean()
    if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        reasons.append("invalid cancellation probabilities")
        ap = np.nan
    else:
        ap = average_precision_score(test.cancelled, prob)
    if not rmse <= 0.70 * baseline:
        reasons.append("ETA improvement below 30%")
    if not ap >= 2 * rate:
        reasons.append("PR-AUC below twice prevalence")
    summary = (f"baseline={baseline:.6f} RMSE={rmse:.6f} reduction={1-rmse/baseline:.2%} "
               f"PR-AUC={ap:.6f} required={2*rate:.6f}")
    return not reasons, summary, reasons


def output_gate(eta, labels):
    reasons = []
    if not np.isin(labels, [0, 1]).all():
        reasons.append("cancellation labels outside {0,1}")
    if not (np.isfinite(eta) & (eta > 0)).all():
        reasons.append("nonpositive or invalid ETA")
    return not reasons, f"min ETA={np.min(eta):.6f} labels={np.unique(labels).tolist()}", reasons


def run(demo_fail=False, minimum=0.05):
    models, info = load_release()
    train, test = [pd.read_csv(f"data/{name}.csv") for name in ("train", "test")]
    if demo_fail:
        train = train.copy()
        train["items"] = 1
        print("Demonstration only | set items to 1 in memory")
    eta = models["eta"].predict(test)
    prob = models["cancel"].predict_proba(test)[:, 1]
    flags = (prob >= info["threshold"]).astype(int)
    gates = {"data": data_gate(train, models, info, minimum),
             "model": model_gate(train, test, eta, prob),
             "output": output_gate(eta, flags)}
    for name, (ok, values, errors) in gates.items():
        print(f"{'PASS' if ok else 'FAIL'} | {name} | {values} | " + (", ".join(errors) or "all checks met"))
    return all(result[0] for result in gates.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo-fail", action="store_true")
    parser.add_argument("--min-minority", type=float, default=0.05)
    args = parser.parse_args()
    if not 0 <= args.min_minority <= 0.5:
        parser.error("minority floor outside [0, 0.5]")
    sys.exit(0 if run(args.demo_fail, args.min_minority) else 1)
