"""Held-out diagnostics required by tasks 9 to 14. Nothing here chooses a model."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from src.cancel import BALANCED, BOOST, LOGISTIC, fitted, probabilities
from src.cancel_metrics import classification_metrics, cost_at
from src.cleaning import SEED
from src.features import ORDER_INPUTS


def class_balance(train, test):
    dummy = DummyClassifier(strategy="constant", constant=0)
    dummy.fit(train[["items"]], train.cancelled)
    rows = []
    for split, orders in (("Train", train), ("Test", test)):
        y = orders.cancelled
        guesses = dummy.predict(orders[["items"]])
        scores = dummy.predict_proba(orders[["items"]])[:, 1]
        ap = average_precision_score(y, scores)
        accuracy = accuracy_score(y, guesses)
        assert abs(ap - y.mean()) < 1e-12 and abs(accuracy - (1 - y.mean())) < 1e-12
        rows.append({"Split": split, "Orders": len(y), "Completed": int((y == 0).sum()),
                     "Cancelled": int(y.sum()), "Dummy accuracy": accuracy, "No-skill PR-AUC": ap})
    return pd.DataFrame(rows)


def leakage_demo(clean_logistic, train, test):
    """The only fit allowed to see these two post-outcome columns. Discard it here."""
    forbidden = ["refund_issued", "delivery_time_min"]
    assert set(forbidden).isdisjoint(ORDER_INPUTS)
    scaler = StandardScaler().fit(train[forbidden])
    encoder = clean_logistic[:2]

    def augmented(orders):
        clean = encoder.transform(orders[ORDER_INPUTS])
        return np.column_stack([clean, scaler.transform(orders[forbidden])])

    leaky = LogisticRegression(random_state=SEED).fit(augmented(train), train.cancelled)
    scores = leaky.predict_proba(augmented(test))[:, 1]
    return roc_auc_score(test.cancelled, scores)


def logistic_audit(models, test):
    sample = test[["order_id", "cancelled"]].head().copy()
    rows, checks = [], []
    for name in (LOGISTIC, BALANCED):
        model = models[name]
        scores = probabilities(model, test)
        flags = model.predict(test[ORDER_INPUTS])
        np.testing.assert_array_equal(flags, scores >= 0.5)
        metrics, manual = classification_metrics(test.cancelled, flags)
        rows.append({"Model": name, **metrics, "ROC-AUC": roc_auc_score(test.cancelled, scores)})
        checks.append({"Model": name, **manual, "Agreement": "PASS"})
        sample[name + " p(1)"] = scores[:5]
        sample[name + " class"] = flags[:5]
    return pd.DataFrame(rows), pd.DataFrame(checks), sample


def tree_audit(tree_pipeline, train, test):
    # Reuse the full, training-fitted tree encoding for both fixed tree designs.
    encoder = tree_pipeline[:2]
    x_train = encoder.transform(train[ORDER_INPUTS])
    x_test = encoder.transform(test[ORDER_INPUTS])
    names = encoder.named_steps["preprocess"].get_feature_names_out().tolist()
    y = train.cancelled.to_numpy()
    proportions = np.bincount(y, minlength=2) / len(y)
    hand_gini = 1 - np.sum(proportions ** 2)
    rows = []
    for name, depth, leaf in (("Unrestricted", None, 1), ("Pre-pruned", 4, 50)):
        tree = DecisionTreeClassifier(
            criterion="gini", max_depth=depth, min_samples_leaf=leaf, random_state=SEED,
        ).fit(x_train, y)
        library_gini = tree.tree_.impurity[0]
        assert abs(hand_gini - library_gini) <= 1e-9
        fit_ap = average_precision_score(y, tree.predict_proba(x_train)[:, 1])
        test_ap = average_precision_score(test.cancelled, tree.predict_proba(x_test)[:, 1])
        rows.append({"Tree": name, "Depth": tree.get_depth(), "Train PR-AUC": fit_ap,
                     "Test PR-AUC": test_ap, "Gap": fit_ap - test_ap,
                     "Hand Gini": f"{hand_gini:.12f}", "Root Gini": f"{library_gini:.12f}"})
    assert tree.get_depth() <= 4
    rules = export_text(tree, feature_names=names, max_depth=4, decimals=4, show_weights=True)
    return pd.DataFrame(rows), rules.strip()


def evaluate(train, test, model, rule):
    """Fit the prescribed diagnostic models on training data after freezing the decision."""
    assert test.order_id.is_unique and set(test.order_id).isdisjoint(train.order_id)
    models = {rule["model"]: model}
    for name in (LOGISTIC, BALANCED, BOOST):
        if name not in models:
            models[name] = fitted(name, train)
    scores = probabilities(model, test)
    decisions = []
    for label, t in (("Locked", rule["threshold"]), ("Default", 0.5)):
        row = cost_at(test.cancelled, scores, t)
        metrics, _ = classification_metrics(test.cancelled, scores >= t)
        assert all(row[k] == metrics[k] for k in ("TN", "FP", "FN", "TP", "precision", "recall"))
        decisions.append({"Rule": label, **row})
    result = {
        "balance": class_balance(train, test),
        "leak_auc": leakage_demo(models[LOGISTIC], train, test),
        "logistic": logistic_audit(models, test),
        "trees": tree_audit(models[BOOST], train, test),
        "costs": pd.DataFrame(decisions),
        "test_ap": average_precision_score(test.cancelled, scores),
    }
    return result, models[BOOST]
