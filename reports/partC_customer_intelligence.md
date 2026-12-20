# Customer intelligence

## 1. How many customer groups are useful?

K-Means used only `monthly_orders`, `avg_order_value_inr`, `promo_share` and
`late_night_share` from `data/customers.csv`. Standardising the four measurements
gives them comparable scales. The customer identifier and city were excluded.
Each fit used ten initialisations and seed 42.

WCSS adds squared distances to the assigned centres. The Dunn index divides the
shortest distance between customers in different clusters by the largest distance
between two customers in the same cluster. Both calculations use Euclidean distance.

| K | WCSS | Dunn |
| --- | --- | --- |
| 2 | 3587.042519 | 0.174048 |
| 3 | 900.642647 | 0.334182 |
| 4 | 811.790502 | 0.010842 |
| 5 | 741.751326 | 0.01377 |
| 6 | 702.148664 | 0.028165 |
| 7 | 667.213076 | 0.028165 |

The selected solution has **K = 3**. Going from 2 to 3 groups reduced WCSS by 74.89%.
Adding a fourth group reduced it by only 9.87%. This is the sharpest bend in the
WCSS curve, and the Dunn index peaks at 0.334182 at the same K.

## 2. Customer profiles

The table covers 1800 customers. Means are in the original units.
A share of 0.10 means one in ten orders. The proposed actions are ideas to test.

| Cluster | Name | Customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share | Proposed action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Late-night, larger baskets | 338 | 5.075976 | 647.267929 | 0.150118 | 0.401598 | Show open kitchens with higher-value meal bundles in the evening. |
| 1 | Occasional, smaller baskets | 842 | 3.06304 | 280.61848 | 0.100843 | 0.054454 | Offer easy reordering of a previous low-cost meal. |
| 2 | Frequent promo users | 620 | 9.007887 | 421.313806 | 0.45079 | 0.097419 | Test a repeat-order reward against the existing discount. |

### Principal components

PCA used the same four standardised columns. PC1 accounts for 53.4105% of variance
and PC2 accounts for 40.4573%. Together they account for 93.8679%.
The minimum number of components for at least 95% is **3**.
The four variance ratios sum to 1.000000000.

| Component | Explained variance ratio | Cumulative ratio |
| --- | --- | --- |
| PC1 | 0.534105293 | 0.534105293 |
| PC2 | 0.404573496 | 0.938678789 |
| PC3 | 0.033699143 | 0.972377932 |
| PC4 | 0.027622068 | 1.000000000 |

### Two-dimensional centroid coordinates

Each point below is the projection of a centre fitted in all four dimensions.

| Cluster | PC1 | PC2 |
| --- | --- | --- |
| 0 | 1.43396 | 2.230463 |
| 1 | -1.510578 | 0.039807 |
| 2 | 1.269723 | -1.270023 |

## 3. Which baskets look unusual?

The two original Part A splits give 11,960 distinct cleaned orders. Extreme
baskets remain unchanged. This separate unsupervised exercise uses the combined
population for medians and fences. It leaves all Part A and B files untouched.

The five medians were `items` 4, `order_value_inr` 710, `distance_km` 3.55, `prep_time_min` 18.2, `rider_load` 2. Only missing fields received a fill.

- The z-score rule flags an absolute score above 3. The basket mean was INR
  1019.227759 and the population standard deviation was INR 2721.371324.
- The IQR rule flags values outside the 1.5 × IQR fences of INR -583.50
  and INR 2052.50.
- Isolation Forest used those five fields, 100 trees, contamination 0.01 and seed 42.

All masks were fixed before reading `data/anomaly_truth.csv`. Scoring matched flags to
the 120 injected baskets by order ID.

| Detector | Flagged | TP | FP | FN | TN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Absolute z > 3 | 120 | 120 | 0 | 0 | 11840 | 1 | 1 | 1 |
| IQR fences | 156 | 120 | 36 | 0 | 11804 | 0.769231 | 1 | 0.869565 |
| Isolation Forest (0.01) | 120 | 117 | 3 | 3 | 11837 | 0.975 | 0.975 | 0.975 |

## 4. Sensitivity to the assumed anomaly rate

Only contamination changes across the three Isolation Forest fits.

| Contamination | Flagged | TP | FP | FN | TN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 0 | 60 | 11840 | 1 | 0.5 | 0.666667 |
| 0.01 | 120 | 117 | 3 | 3 | 11837 | 0.975 | 0.975 | 0.975 |
| 0.02 | 240 | 120 | 120 | 0 | 11720 | 0.5 | 1 | 0.666667 |

## 5. Restaurant recommendations

The separate panel contains 19,694 ratings from 2,996 active users.
The complete matrix has 3,000 rows and 80 columns, including
4 empty rows. Sparsity is 1 − observed ratings / available cells,
or **0.917941667** (91.7942%). Panel user IDs never join to
customer IDs.

### Evaluation on held-out ratings

A random 80/20 split with seed 42 gave 15,755 fitting rows and
3,939 held-out rows. Only the fitting rows supplied the user means,
global mean (2.938432) and item similarities.

Each observed rating was centred on that user's mean. Unrated cells became zero
after centring. Cosine similarity compares the resulting restaurant columns.
Only restaurants rated by the user and having strictly positive similarity to the
target are eligible neighbours. The ten highest similarities
are retained, resolving ties by smaller restaurant ID.

The prediction equals the user's mean plus the similarity-weighted sum of the
neighbours' centred ratings divided by the sum of their absolute similarities.
An empty neighbourhood returns the user's mean. A user without fitting ratings
receives the global training mean, which applied to 10 held-out rows.

| Predictor | Test RMSE |
| --- | --- |
| Global training mean | 1.175105 |
| Item-based collaborative filtering | 1.005450 |

### Top five after refitting on all ratings

The refit uses every observed rating. Candidate lists exclude all restaurants
rated by that user, including those in the holdout. The ranking uses predicted ratings rounded to six decimals,
then ascending restaurant ID. Evaluation above used unrounded predictions.

| User | Rank | Restaurant ID | Predicted rating |
| --- | --- | --- | --- |
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |

### Why user 3 has tied scores

The three observed ratings are 2, 4, 2. Their mean is **2.666667**.
For each of the five candidates, restaurant 28 was the only eligible
neighbour and its observed rating was 4. With one neighbour
the similarity cancels in the weighted average. Adding the centred rating back to
the mean gives **4.000000**. This explains the reference list
even though the brief describes the tied prediction as the user's mean.

<!-- Personal analysis -->

## Interpretation (draft)

### Limitations of PCA

The two displayed axes retain 93.87% of the variance, so they hide some
differences between customers with similar coordinates. PCA favours directions of high
variation, which can overlook smaller differences in promotion use that matter for a campaign.

### Deployment decision

I would use the z-score rule for initial review. It caught 120 of 120 injected baskets with 0 false alerts. IQR produced 36 false alerts, and the 1% forest missed 3 anomalies. Part A found strong right skew (10.577801), so ordinary expensive orders could trigger false alarms. Many extreme values can raise the mean and inflate the standard deviation, masking unusual baskets. The observed recall of 100.0% shows no missed injections from masking here. I would review borderline cases as prices and order sizes change.

### What the rating errors suggest

Item-based filtering reduced RMSE by 0.169655 rating points.
With 91.79% of cells empty, very few restaurants are observed for
each user. A few ratings on similar restaurants still convey individual preferences
that a single global mean ignores. Sparse overlap also makes some predictions depend
on just one neighbour, as the third user's list shows.
