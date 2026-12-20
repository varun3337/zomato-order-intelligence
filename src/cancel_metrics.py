"""Metrics and the order-confirmation cost rule used in Part B."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score,
)

FN_COST = 120
FP_COST = 15
THRESHOLDS = np.arange(5, 96) / 100


def check_probabilities(scores):
    scores = np.asarray(scores, dtype=float)
    assert scores.ndim == 1 and np.isfinite(scores).all()
    assert np.all((0 <= scores) & (scores <= 1))
    return scores


def classification_metrics(labels, flags):
    """Check sklearn's binary metrics against the four confusion cells."""
    tn, fp, fn, tp = map(int, confusion_matrix(labels, flags, labels=[0, 1]).ravel())
    assert tn + fp + fn + tp == len(labels)
    manual = {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }
    library = {
        "precision": precision_score(labels, flags, zero_division=0),
        "recall": recall_score(labels, flags, zero_division=0),
        "f1": f1_score(labels, flags, zero_division=0),
    }
    for metric, value in library.items():
        assert abs(value - manual[metric]) < 1e-12, f"Mismatch for {metric}"
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp, **library}, manual


def fold_metrics(labels, scores):
    scores = check_probabilities(scores)
    metrics, _ = classification_metrics(labels, scores >= 0.5)
    return {
        **{key: metrics[key] for key in ("precision", "recall", "f1")},
        "pr_auc": average_precision_score(labels, scores),
        "roc_auc": roc_auc_score(labels, scores),
    }


def cost_at(labels, scores, threshold):
    """Threshold equality counts as a flag. No rounding before the comparison."""
    scores = check_probabilities(scores)
    flagged = scores >= threshold
    y = np.asarray(labels)
    assert y.shape == scores.shape and np.isin(y, [0, 1]).all()
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    fn = int((~flagged & (y == 1)).sum())
    tn = len(y) - tp - fp - fn
    cost = FN_COST * fn + FP_COST * fp
    return {
        "threshold": float(threshold), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "cost_inr": cost, "inr_per_1000": 1000 * cost / len(y),
    }


def cost_sweep(labels, oof_scores):
    """Use a complete set of training predictions from held-out folds."""
    sweep = pd.DataFrame([cost_at(labels, oof_scores, t) for t in THRESHOLDS])
    assert len(sweep) == 91 and sweep.threshold.is_monotonic_increasing
    assert sweep.FN.is_monotonic_increasing and sweep.FP.is_monotonic_decreasing
    # The denominator is fixed. Integer cost avoids floating-point ties.
    best = sweep.loc[sweep.cost_inr.idxmin(), "threshold"]
    return sweep, float(best)
