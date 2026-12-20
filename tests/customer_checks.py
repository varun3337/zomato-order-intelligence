"""Independent checks of the Part C report and the calculations behind it."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import zscore
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from src.anomalies import FEATURES, anomaly_analysis, read_clean_orders
from src.cleaning import DATA, clean_orders, read_orders
from src.customer_report import NOTES, REPORT, measured_sections
from src.recommender import ItemCF, read_ratings, recommendation_analysis
from src.segmentation import BEHAVIOUR, dunn_index, segment_customers


def check_segments():
    # Nearest cross-cluster pair is four units apart. Larger diameter is two.
    toy = np.array([[0.0], [2.0], [6.0], [7.0]])
    assert dunn_index(toy, np.array([1, 1, 2, 2])) == 2.0
    customers = pd.read_csv(DATA / "customers.csv")
    segments = segment_customers(customers)
    scores = segments["scores"]
    assert scores.K.tolist() == list(range(2, 8))
    assert scores.WCSS.is_monotonic_decreasing
    values = customers[BEHAVIOUR].to_numpy()
    x = (values - values.mean(axis=0)) / values.std(axis=0)
    distances = pdist(x)
    for row in scores.itertuples(index=False):
        model = KMeans(n_clusters=row.K, n_init=10, random_state=42).fit(x)
        labels = model.labels_
        same = pdist(labels[:, None], metric="hamming") == 0
        ratio = distances[~same].min() / distances[same].max()
        np.testing.assert_allclose(row.Dunn, ratio, atol=1e-10, rtol=0)
        # Inertia uses the fitted centres at convergence, even if labels just changed.
        squared = cdist(x, model.cluster_centers_, metric="sqeuclidean")
        wcss = squared.min(axis=1).sum()
        np.testing.assert_allclose(wcss, row.WCSS, rtol=1e-10)

    assert segments["elbow"] == segments["best_dunn"] == 3
    profiles = segments["profiles"]
    assert profiles.Customers.sum() == len(customers) == 1800
    np.testing.assert_allclose(np.average(profiles[BEHAVIOUR], weights=profiles.Customers, axis=0),
                               values.mean(axis=0))
    # Eigenvalues of the covariance matrix independently verify the PCA percentages.
    eigenvalues = np.linalg.eigvalsh(np.cov(x.T))[::-1]
    np.testing.assert_allclose(segments["variance"], eigenvalues / eigenvalues.sum(),
                               atol=1e-10, rtol=0)
    explained = segments["variance"].cumsum()
    assert abs(explained[-1] - 1) < 1e-6
    assert segments["keep"] == 3 and explained[1] < 0.95 <= explained[2]
    assert segments["centers"].shape == (3, 3)
    print("PASS | Six WCSS and Dunn scores, profile totals and PCA explained variance")
    return segments


def check_anomalies():
    a = anomaly_analysis()
    orders = read_clean_orders()
    raw = clean_orders(read_orders()).set_index("order_id")[FEATURES].sort_index()
    combined = orders.set_index("order_id")[FEATURES].sort_index()
    pd.testing.assert_frame_equal(raw, combined, check_dtype=False)
    x = orders[FEATURES].fillna(orders[FEATURES].median()).to_numpy()
    assert np.isfinite(x).all()
    q1, q3 = np.percentile(x[:, 1], [25, 75])
    z = np.abs(zscore(x[:, 1])) > 3
    iqr = (x[:, 1] < q1 - 1.5 * (q3 - q1)) | (x[:, 1] > q3 + 1.5 * (q3 - q1))
    # A fixed score vector gives an independent percentile check of all three fits.
    forest = IsolationForest(n_estimators=100, random_state=42, n_jobs=1).fit(x)
    scores = forest.score_samples(x)
    masks = [scores < np.quantile(scores, rate) for rate in (0.005, 0.01, 0.02)]
    truth = set(pd.read_csv(DATA / "anomaly_truth.csv").order_id)
    y = orders.order_id.isin(truth).to_numpy()
    assert y.sum() == len(truth) == 120
    assert a["sensitivity"].Contamination.tolist() == [0.005, 0.01, 0.02]
    rows = pd.concat([a["scores"], a["sensitivity"]], ignore_index=True)
    assert len(rows) == 6
    for row, mask in zip(rows.itertuples(index=False), [z, iqr, masks[1], *masks]):
        p, r, f, _ = precision_recall_fscore_support(y, mask, average="binary", zero_division=0)
        assert row.Flagged == mask.sum() and row.TP == (y & mask).sum()
        assert row.FP == (~y & mask).sum() and row.FN == (y & ~mask).sum()
        np.testing.assert_allclose([p, r, f], [row.Precision, row.Recall, row.F1], atol=1e-12)
    part_a = (REPORT.parent / "partA_data_audit.md").read_text(encoding="utf-8")
    assert f"| order_value_inr | {a['skew']:.6f} |" in part_a
    print("PASS | Original baskets intact, all three methods and three contamination rates rescored")
    return a


def check_neighbour_rules():
    # A deliberate tie for the tenth slot. The middle rating equals the user's mean.
    toy = pd.DataFrame({"user_id": [1] * 11, "restaurant_id": range(1, 12),
                        "rating": [1] * 5 + [3] + [5] * 5})
    model = ItemCF(toy)
    model.similarity[11, :] = 0
    model.similarity[11, :11] = 0.25
    assert model.neighbours(1, 12).tolist() == list(range(10))
    assert model.predict(1, 12) == 2.8
    model.similarity[11, :11] = -0.1
    assert model.predict(1, 12) == model.means[0]
    model.similarity[11, 0] = 0.25
    model.similarity[11, 10] = 0.75
    assert model.predict(1, 12) == 4.0
    print("PASS | Positive-only neighbours, ten-item cap, ID tie-break, zero residual and mean fallback")


def check_recommendations():
    results = recommendation_analysis()
    ratings = read_ratings()
    train, test = train_test_split(ratings, test_size=0.20, random_state=42)
    assert len(train) == results["train_size"] and len(test) == results["test_size"]
    assert np.isclose(results["sparsity"], 1 - len(ratings) / (3000 * 80))
    model = ItemCF(train)
    # Calculate similarities independently from an item-by-item dot product.
    pivot = train.pivot(index="user_id", columns="restaurant_id", values="rating")
    residuals = pivot.sub(pivot.mean(axis=1), axis=0).fillna(0).to_numpy()
    norms = np.linalg.norm(residuals, axis=0)
    sims = (residuals.T @ residuals) / np.outer(norms, norms)
    np.testing.assert_allclose(sims, model.similarity, atol=1e-12)
    baseline = float(train.rating.mean())
    users = {u: dict(zip(g.restaurant_id, g.rating)) for u, g in train.groupby("user_id")}
    estimates = []
    cold = 0
    for u, target in test[["user_id", "restaurant_id"]].itertuples(index=False):
        known = users.get(u, {})
        assert target not in known
        if not known:
            cold += 1
            estimates.append(baseline)
            continue
        weights = sims[target - 1]
        positive = [item for item in known if weights[item - 1] > 0]
        best = sorted(positive, key=lambda item: (-weights[item - 1], item))[:10]
        if not best:
            estimates.append(sum(known.values()) / len(known))
        else:
            # For positive weights the centred formula reduces to a weighted rating mean.
            total = sum(weights[item - 1] for item in best)
            estimates.append(sum(weights[item - 1] * known[item] for item in best) / total)

    assert cold == results["cold_rows"] and cold > 0
    assert results["mean"] == baseline
    assert abs(results["baseline"] - root_mean_squared_error(test.rating, np.full(len(test), baseline))) < 1e-12
    assert abs(results["item_rmse"] - root_mean_squared_error(test.rating, estimates)) < 1e-10
    assert results["item_rmse"] < results["baseline"]
    print(f"PASS | Both RMSEs verified across {len(test)} held-out ratings including {cold} cold starts")

    full = ItemCF(ratings)
    expected = {1: [71, 58, 56, 46, 6], 2: [42, 68, 10, 8, 59], 3: [1, 11, 12, 13, 14]}
    for u, wanted in expected.items():
        rated = set(ratings.loc[ratings.user_id == u, "restaurant_id"])
        candidates = [(i, round(full.predict(u, i), 6)) for i in range(1, 81) if i not in rated]
        ranked = sorted(candidates, key=lambda pair: (-pair[1], pair[0]))[:5]
        actual = results["top"].loc[results["top"].User == u]
        assert actual["Restaurant ID"].tolist() == wanted == [i for i, _ in ranked]
        assert rated.isdisjoint(wanted)
        assert actual["Predicted rating"].tolist() == [f"{score:.6f}" for _, score in ranked]
    assert full.means[2] == 8 / 3
    assert all(score == 4 for _, score in full.top_five(3))
    print("PASS | All three refitted lists, 15 unseen restaurants and six-decimal ranking")
    return results


def main():
    segments = check_segments()
    anomalies = check_anomalies()
    check_neighbour_rules()
    ratings = check_recommendations()
    report = REPORT.read_text(encoding="utf-8")
    assert "{{" not in report, "Run scripts/partC_customer.py first."
    measured, notes = report.split(NOTES, 1)
    assert measured.strip() == measured_sections(segments, anomalies, ratings).strip()
    deployment = notes.split("### Deployment decision", 1)[1].split("###", 1)[0]
    assert 0 < len(deployment.split()) <= 120
    print(f"PASS | Report tables match and deployment paragraph contains {len(deployment.split())} words")
    print("Part C checks passed")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
