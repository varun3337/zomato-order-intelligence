"""Build the Part C Markdown tables and leave interpretation open for editing."""

from pathlib import Path

from src.recommender import N_ITEMS, N_USERS
from src.reporting import markdown_table as table

REPORT = Path("reports/partC_customer_intelligence.md")
NOTES = "<!-- Personal analysis -->"


def name_segments(profiles):
    """Assign descriptive names from the observed behaviour, independent of label order."""
    groups = profiles.set_index("Cluster")
    frequent = groups.monthly_orders.idxmax()
    late = groups.late_night_share.idxmax()
    occasional = groups.monthly_orders.idxmin()
    assert len({frequent, late, occasional}) == len(groups) == 3
    assert frequent == groups.promo_share.idxmax()
    assert late == groups.avg_order_value_inr.idxmax()
    return {
        frequent: ("Frequent promo users", "Test a repeat-order reward against the existing discount."),
        late: ("Late-night, larger baskets", "Show open kitchens with higher-value meal bundles in the evening."),
        occasional: ("Occasional, smaller baskets", "Offer easy reordering of a previous low-cost meal."),
    }


def segmentation_section(segments):
    scores = segments["scores"]
    k = segments["elbow"]
    wcss = scores.set_index("K").WCSS
    drop_before = 100 * (1 - wcss[k] / wcss[k - 1])
    drop_after = 100 * (1 - wcss[k + 1] / wcss[k])
    dunn = scores.set_index("K").Dunn.loc[k]
    profiles = segments["profiles"].copy()
    names = name_segments(profiles)
    profiles.insert(1, "Name", profiles.Cluster.map(lambda label: names[label][0]))
    profiles["Proposed action"] = profiles.Cluster.map(lambda label: names[label][1])
    pc1, pc2 = segments["variance"][:2]
    return f"""## 1. How many customer groups are useful?

K-Means used only `monthly_orders`, `avg_order_value_inr`, `promo_share` and
`late_night_share` from `data/customers.csv`. Standardising the four measurements
gives them comparable scales. The customer identifier and city were excluded.
Each fit used ten initialisations and seed 42.

WCSS adds squared distances to the assigned centres. The Dunn index divides the
shortest distance between customers in different clusters by the largest distance
between two customers in the same cluster. Both calculations use Euclidean distance.

{table(scores)}

The selected solution has **K = {k}**. Going from {k - 1} to {k} groups reduced WCSS by {drop_before:.2f}%.
Adding a fourth group reduced it by only {drop_after:.2f}%. This is the sharpest bend in the
WCSS curve, and the Dunn index peaks at {dunn:.6f} at the same K.

## 2. Customer profiles

The table covers {profiles.Customers.sum()} customers. Means are in the original units.
A share of 0.10 means one in ten orders. The proposed actions are ideas to test.

{table(profiles)}

### Principal components

PCA used the same four standardised columns. PC1 accounts for {100 * pc1:.4f}% of variance
and PC2 accounts for {100 * pc2:.4f}%. Together they account for {100 * (pc1 + pc2):.4f}%.
The minimum number of components for at least 95% is **{segments['keep']}**.
The four variance ratios sum to {segments['variance'].sum():.9f}.

{table(segments['variance_table'])}

### Two-dimensional centroid coordinates

Each point below is the projection of a centre fitted in all four dimensions.

{table(segments['centers'])}
"""


def anomaly_section(a):
    medians = ", ".join(f"`{name}` {value:g}" for name, value in a["medians"].items())
    return f"""## 3. Which baskets look unusual?

The two original Part A splits give {a['total']:,} distinct cleaned orders. Extreme
baskets remain unchanged. This separate unsupervised exercise uses the combined
population for medians and fences. It leaves all Part A and B files untouched.

The five medians were {medians}. Only missing fields received a fill.

- The z-score rule flags an absolute score above 3. The basket mean was INR
  {a['mean']:.6f} and the population standard deviation was INR {a['sigma']:.6f}.
- The IQR rule flags values outside the 1.5 × IQR fences of INR {a['low']:.2f}
  and INR {a['high']:.2f}.
- Isolation Forest used those five fields, 100 trees, contamination 0.01 and seed 42.

All masks were fixed before reading `data/anomaly_truth.csv`. Scoring matched flags to
the {a['truth_count']} injected baskets by order ID.

{table(a['scores'])}

## 4. Sensitivity to the assumed anomaly rate

Only contamination changes across the three Isolation Forest fits.

{table(a['sensitivity'])}
"""


def recommendation_section(r):
    ratings = ", ".join(str(v) for v in r["user3_ratings"])
    return f"""## 5. Restaurant recommendations

The separate panel contains {r['observed']:,} ratings from {r['active']:,} active users.
The complete matrix has {N_USERS:,} rows and {N_ITEMS} columns, including
{N_USERS - r['active']} empty rows. Sparsity is 1 − observed ratings / available cells,
or **{r['sparsity']:.9f}** ({100 * r['sparsity']:.4f}%). Panel user IDs never join to
customer IDs.

### Evaluation on held-out ratings

A random 80/20 split with seed 42 gave {r['train_size']:,} fitting rows and
{r['test_size']:,} held-out rows. Only the fitting rows supplied the user means,
global mean ({r['mean']:.6f}) and item similarities.

Each observed rating was centred on that user's mean. Unrated cells became zero
after centring. Cosine similarity compares the resulting restaurant columns.
Only restaurants rated by the user and having strictly positive similarity to the
target are eligible neighbours. The ten highest similarities
are retained, resolving ties by smaller restaurant ID.

The prediction equals the user's mean plus the similarity-weighted sum of the
neighbours' centred ratings divided by the sum of their absolute similarities.
An empty neighbourhood returns the user's mean. A user without fitting ratings
receives the global training mean, which applied to {r['cold_rows']} held-out rows.

| Predictor | Test RMSE |
| --- | --- |
| Global training mean | {r['baseline']:.6f} |
| Item-based collaborative filtering | {r['item_rmse']:.6f} |

### Top five after refitting on all ratings

The refit uses every observed rating. Candidate lists exclude all restaurants
rated by that user, including those in the holdout. The ranking uses predicted ratings rounded to six decimals,
then ascending restaurant ID. Evaluation above used unrounded predictions.

{table(r['top'])}

### Why user 3 has tied scores

The three observed ratings are {ratings}. Their mean is **{r['user3_mean']:.6f}**.
For each of the five candidates, restaurant {r['neighbour']} was the only eligible
neighbour and its observed rating was {r['neighbour_rating']}. With one neighbour
the similarity cancels in the weighted average. Adding the centred rating back to
the mean gives **{r['neighbour_rating']:.6f}**. This explains the reference list
even though the brief describes the tied prediction as the user's mean.
"""


def analysis_draft(segments, a, r):
    retained = segments["variance"][:2].sum()
    z, iqr, forest = a["scores"].itertuples(index=False)
    assert z.F1 >= max(iqr.F1, forest.F1)
    deployment = (
        f"I would use the z-score rule for initial review. It caught {z.TP} of "
        f"{a['truth_count']} injected baskets with {z.FP} false alerts. IQR produced "
        f"{iqr.FP} false alerts, and the 1% forest missed {forest.FN} anomalies. "
        f"Part A found strong right skew ({a['skew']:.6f}), so ordinary expensive "
        "orders could trigger false alarms. Many extreme values can raise the mean and "
        "inflate the standard deviation, masking unusual baskets. The observed recall "
        f"of {100 * z.Recall:.1f}% shows no missed injections from masking here. "
        "I would review borderline cases as prices and order sizes change."
    )
    assert len(deployment.split()) <= 120
    assert r["item_rmse"] < r["baseline"]
    return f"""## Interpretation (draft)

### Limitations of PCA

The two displayed axes retain {100 * retained:.2f}% of the variance, so they hide some
differences between customers with similar coordinates. PCA favours directions of high
variation, which can overlook smaller differences in promotion use that matter for a campaign.

### Deployment decision

{deployment}

### What the rating errors suggest

Item-based filtering reduced RMSE by {r['baseline'] - r['item_rmse']:.6f} rating points.
With {100 * r['sparsity']:.2f}% of cells empty, very few restaurants are observed for
each user. A few ratings on similar restaurants still convey individual preferences
that a single global mean ignores. Sparse overlap also makes some predictions depend
on just one neighbour, as the third user's list shows.
"""


def measured_sections(segments, anomalies, ratings):
    return "\n".join(["# Customer intelligence\n", segmentation_section(segments),
                      anomaly_section(anomalies), recommendation_section(ratings)])


def write_report(segments, anomalies, ratings):
    body = measured_sections(segments, anomalies, ratings)
    notes = analysis_draft(segments, anomalies, ratings)
    previous = REPORT.read_text(encoding="utf-8") if REPORT.exists() else ""
    if NOTES in previous and "<!-- Part C template -->" not in previous:
        notes = previous.split(NOTES, 1)[1].strip()
        print("Existing analysis retained. Check it against the current results.")
    REPORT.parent.mkdir(exist_ok=True)
    report = body + "\n" + NOTES + "\n\n" + notes.strip() + "\n"
    REPORT.write_text(report, encoding="utf-8")
    print(report)
