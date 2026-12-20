"""Verify saved Stage 3 artifacts. Request --replay to repeat training on the same CPU setup."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from src.cancel import digest
from src.cleaning import DATA
from src.features import ORDER_INPUTS
from src.neural import CHECKPOINT, load_best, predict_logits, set_seeds, train_network
from src.neural_eval import (
    DECISION, HISTORY, SWEEP, choose_for_service, dense_features, development_reference,
    metric_row, read_stage2,
)
from src.neural_report import NOTES, REPORT, epoch_table
from src.reporting import markdown_table


def check_epochs(history, decision):
    assert list(history.epoch) == list(range(1, len(history) + 1))
    best_epoch = int(history.val_pr_auc.idxmax()) + 1
    assert history.loc[history.best, "epoch"].tolist() == [best_epoch]
    assert best_epoch == decision["best_epoch"]
    assert len(history) == decision["stop_epoch"] == min(best_epoch + 8, 60)
    best_ap, stale, lr = -1.0, 0, 0.001
    for row in history.itertuples(index=False):
        assert abs(lr - row.lr) < 1e-12
        assert row.train_loss > 0 and row.val_loss > 0 and 0 <= row.val_pr_auc <= 1
        if row.val_pr_auc > best_ap:
            best_ap, stale = row.val_pr_auc, 0
        else:
            stale += 1
            if stale % 3 == 0:
                lr = max(lr * 0.5, 1e-6)
        assert stale == row.stale
        if row.epoch < len(history):
            assert stale < 8
    assert abs(best_ap - decision["best_ap"]) < 1e-12
    print(f"PASS | Learning rates, best epoch {best_epoch} and stop at epoch {len(history)}")


def check_network(x_fit, y_fit, x_valid, y_valid, history, decision, *, replay):
    width = x_fit.shape[1]
    assert CHECKPOINT.stat().st_size == decision["checkpoint_bytes"] < 25_000_000
    assert digest(CHECKPOINT) == decision["checkpoint_sha256"]
    model = load_best(width)
    layers = list(model.layers)
    assert [type(layer) for layer in layers] == [
        nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Linear,
    ]
    assert [(layer.in_features, layer.out_features) for layer in layers if isinstance(layer, nn.Linear)] == [
        (width, 64), (64, 32), (32, 1),
    ]
    assert [layer.num_features for layer in layers if isinstance(layer, nn.BatchNorm1d)] == [64, 32]
    total = sum(parameter.numel() for parameter in model.parameters())
    assert total == 64 * width + 2369 == decision["counts"]["formula"] == decision["counts"]["pytorch"]
    assert abs(decision["positive_weight"] - (y_fit == 0).sum() / y_fit.sum()) < 1e-12
    assert decision["batches_per_epoch"] == (len(y_fit) + 255) // 256
    assert 0 <= decision["max_logit_error"] <= 1e-6
    logits = predict_logits(model, x_valid)
    assert not logits.requires_grad and not model.training
    assert logits.shape == (len(y_valid),)
    # Check the stored run on its own merits, independently of new optimisation steps.
    restored = load_best(width)
    torch.testing.assert_close(predict_logits(restored, x_valid), logits, atol=1e-6, rtol=0)
    for layer in layers:
        if isinstance(layer, nn.BatchNorm1d):
            assert layer.num_batches_tracked.item() == decision["best_epoch"] * decision["batches_per_epoch"]
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([decision["positive_weight"]]))
    targets = torch.tensor(y_valid, dtype=torch.float32)
    with torch.no_grad():
        loss = loss_fn(logits, targets).item()
    assert abs(loss - history.loc[history.best, "val_loss"].item()) <= 1e-6
    print(f"PASS | {width} inputs, {total} parameters, checkpoint logits and best validation loss")

    # A strict comparison of entire training trajectories requires the training environment.
    if replay:
        with TemporaryDirectory(dir=".") as work:
            repeat, _, repeated, _ = train_network(
                x_fit, y_fit, x_valid, y_valid, checkpoint=Path(work) / "repeat.pt",
            )
            pd.testing.assert_frame_equal(repeated, history.drop(columns="best"), atol=1e-9, rtol=0)
            torch.testing.assert_close(predict_logits(repeat, x_valid), logits, atol=1e-6, rtol=0)
        print("PASS | Strict training replay matched all epochs and best validation logits")
    return model, logits.sigmoid().numpy()


def check_threshold(labels, scores, decision):
    sweep = pd.read_csv(SWEEP, float_precision="round_trip")
    assert len(sweep) == 91
    costs = []
    for index, row in enumerate(sweep.itertuples(index=False), start=5):
        assert row.threshold == index / 100
        cm = confusion_matrix(labels, scores >= row.threshold, labels=[0, 1])
        assert list(cm.ravel()) == [row.TN, row.FP, row.FN, row.TP]
        cost = 120 * cm[1, 0] + 15 * cm[0, 1]
        assert cost == row.cost_inr
        assert abs(1000 * cost / len(labels) - row.inr_per_1000) < 1e-9
        costs.append((cost, row.threshold))
    assert min(costs)[1] == decision["threshold"]
    assert abs(average_precision_score(labels, scores) - decision["best_ap"]) < 1e-12
    print(f"PASS | All validation costs and the frozen neural cutoff {decision['threshold']:.2f}")


def main(replay=False):
    set_seeds()
    report = REPORT.read_text(encoding="utf-8")
    assert "{{" not in report, "Run scripts/partB_neural.py before checking the results."
    assert all(f"## {task}." in report for task in range(17, 22))
    d = json.loads(DECISION.read_text(encoding="utf-8"))
    pipe, rule = read_stage2()
    assert d["stage2_threshold"] == rule["threshold"] and d["seed"] == 42
    assert d["stage2_sha256"] == rule["model_sha256"] and d["train_sha256"] == rule["train_sha256"]
    train = pd.read_csv(DATA / "train.csv")
    fit, valid = train_test_split(train, test_size=0.2, stratify=train.cancelled, random_state=42)
    assert len(fit) == d["fit_rows"] and len(valid) == d["val_rows"]
    x_fit, x_valid = dense_features(pipe, fit), dense_features(pipe, valid)
    y_fit, y_valid = fit.cancelled.to_numpy(), valid.cancelled.to_numpy()
    assert y_fit.sum() == d["fit_positive"] and y_valid.sum() == d["val_positive"]
    history = pd.read_csv(HISTORY, float_precision="round_trip")
    assert epoch_table(history) in report
    check_epochs(history, d)
    model, scores = check_network(x_fit, y_fit, x_valid, y_valid, history, d, replay=replay)
    check_threshold(y_valid, scores, d)
    dev = pd.DataFrame([
        development_reference(pipe, rule["model"], x_fit, y_fit, x_valid, y_valid),
        metric_row(d["model"], y_valid, scores, d["threshold"]),
    ])
    assert markdown_table(dev) in report and choose_for_service(dev) == d["recommendation"]
    test = pd.read_csv(DATA / "test.csv")
    assert test.order_id.is_unique and set(test.order_id).isdisjoint(train.order_id)
    y = test.cancelled.to_numpy()
    tree = pipe.predict_proba(test[ORDER_INPUTS])[:, 1]
    neural = predict_logits(model, dense_features(pipe, test)).sigmoid().numpy()
    results = pd.DataFrame([
        metric_row(rule["model"], y, tree, rule["threshold"]),
        metric_row(d["model"], y, neural, d["threshold"]),
    ])
    assert markdown_table(results) in report
    for row in results.to_dict("records"):
        assert abs((120 * row["FN"] + 15 * row["FP"]) * 1000 / len(y) - row["INR per 1,000"]) < 1e-9
    notes = report.split(NOTES, 1)[1]
    words = " ".join(line for line in notes.splitlines() if not line.startswith("#")).split()
    assert 0 < len(words) <= 150, "Keep the recommendation between 1 and 150 words."
    print(f"PASS | Two models on {len(y)} test orders and a {len(words)}-word recommendation")
    print("Neural checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true",
                        help="Repeat optimisation immediately after training on this runtime.")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(replay=args.replay)
