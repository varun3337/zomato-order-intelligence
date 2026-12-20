# Part E — Serving and responsible AI

## What the service does

At checkout, `POST /predict/eta` runs {{eta_name}} ({{eta_version}}, {{width_eta}} transformed features) and `POST /predict/cancel-risk` runs {{cancel_name}} ({{cancel_version}}, {{width_cancel}} features). The API flags scores at or above {{cutoff}}. Each saved pipeline starts with the same `build_features` function and a frozen training count dictionary. Raw inputs and versions are visible at `GET /info`. The other reads are `GET /` and `GET /health`.

`POST /support/ask` invokes the Part D input checks, retrieval, similarity decision and response filter. The language backend for this run is {{backend}}. The model can still fail to answer a question even when the policy is present. Refusals and incomplete replies need an escalation route.

## Validation and release

The service checks five complete orders against the offline models at absolute tolerance 1e-9. Tests also cover invalid requests and an injection attempt. See `docs/verification_log.md` for command outputs and the controlled gate failure.

The data gate checks the training inputs, binary target, minority share, fitted widths and values after preprocessing. The configurable 5% minimum allows a genuinely rare event while still catching a sudden loss of positive examples. Model gates require at least 30% improvement over mean ETA and average precision at least twice the cancellation rate. Outputs must be positive times and binary flags. Packaging evidence comes from {{runtime}}.

## Monitoring

| Prediction requests | Errors | Last risk requests | Flagged share | P50 ms | P95 ms | P99 ms |
| --- | --- | --- | --- | --- | --- | --- |
| {{requests}} | {{errors}} | {{window}} | {{flag_share}} | {{p50}} | {{p95}} | {{p99}} |

The sample covers 80 ETA and 120 cancellation calls processed sequentially. Latency starts on receipt by the application and excludes network travel, cold start and LLM generation. The slowest percentile reveals customer waits that a mean can hide. Counters are per worker and reset on restart.

ETA confidence is the validation fraction within ten minutes ({{eta_confidence}}), shared by all orders. Risk confidence uses the score of the class chosen by the cost rule. Support uses the top cosine score, or zero when retrieval is skipped. These are diagnostic signals with different meanings. Failed requests have no prediction or confidence.

## Input drift

The {{training}} training rows are the reference for both comparisons with {{test}} orders. KS uses observed numeric values. PSI uses up to ten training quantile bins with duplicate edges removed and open outer limits. Empty shares receive 0.0001. The sum is (current share minus reference share) times the natural log of their ratio across bins. A single promo bin always gives zero PSI and cannot reveal a change in promo mix.

Weather includes clear, rain, heavy rain and missing. Training has {{train_missing}} missing weather entries and test has {{test_missing}}. PSI below 0.1 means no drift, 0.1 through 0.2 means monitor, and above 0.2 means significant drift.

### Original test orders

| Feature | Use | Bins | KS | KS p | PSI | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| items | {{original_1_use}} | {{original_1_bins}} | {{original_1_ks}} | {{original_1_ks_p}} | {{original_1_psi}} | {{original_1_decision}} |
| order_value_inr | {{original_2_use}} | {{original_2_bins}} | {{original_2_ks}} | {{original_2_ks_p}} | {{original_2_psi}} | {{original_2_decision}} |
| distance_km | {{original_3_use}} | {{original_3_bins}} | {{original_3_ks}} | {{original_3_ks_p}} | {{original_3_psi}} | {{original_3_decision}} |
| prep_time_min | {{original_4_use}} | {{original_4_bins}} | {{original_4_ks}} | {{original_4_ks_p}} | {{original_4_psi}} | {{original_4_decision}} |
| rider_load | {{original_5_use}} | {{original_5_bins}} | {{original_5_ks}} | {{original_5_ks_p}} | {{original_5_psi}} | {{original_5_decision}} |
| promo_used | {{original_6_use}} | {{original_6_bins}} | {{original_6_ks}} | {{original_6_ks_p}} | {{original_6_psi}} | {{original_6_decision}} |
| weather | {{original_7_use}} | {{original_7_bins}} | {{original_7_ks}} | {{original_7_ks_p}} | {{original_7_psi}} | {{original_7_decision}} |

### Shifted copy

Add 4 km to each observed distance. Sample from all non-heavy rows including missing weather with seed 42. Reclassifying {{added}} rows moves heavy rain from {{before}} to {{after}}, the nearest whole row to 25%.

| Feature | Use | Bins | KS | KS p | PSI | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| items | {{shifted_1_use}} | {{shifted_1_bins}} | {{shifted_1_ks}} | {{shifted_1_ks_p}} | {{shifted_1_psi}} | {{shifted_1_decision}} |
| order_value_inr | {{shifted_2_use}} | {{shifted_2_bins}} | {{shifted_2_ks}} | {{shifted_2_ks_p}} | {{shifted_2_psi}} | {{shifted_2_decision}} |
| distance_km | {{shifted_3_use}} | {{shifted_3_bins}} | {{shifted_3_ks}} | {{shifted_3_ks_p}} | {{shifted_3_psi}} | {{shifted_3_decision}} |
| prep_time_min | {{shifted_4_use}} | {{shifted_4_bins}} | {{shifted_4_ks}} | {{shifted_4_ks_p}} | {{shifted_4_psi}} | {{shifted_4_decision}} |
| rider_load | {{shifted_5_use}} | {{shifted_5_bins}} | {{shifted_5_ks}} | {{shifted_5_ks_p}} | {{shifted_5_psi}} | {{shifted_5_decision}} |
| promo_used | {{shifted_6_use}} | {{shifted_6_bins}} | {{shifted_6_ks}} | {{shifted_6_ks_p}} | {{shifted_6_psi}} | {{shifted_6_decision}} |
| weather | {{shifted_7_use}} | {{shifted_7_bins}} | {{shifted_7_ks}} | {{shifted_7_ks_p}} | {{shifted_7_psi}} | {{shifted_7_decision}} |

## Cancellation decisions by city

Selection measures how often the team intervenes. TPR measures the share of cancellations flagged, FPR the share of completed orders flagged and precision the share of flags that were cancellations.

| City | Orders | Cancellations | Selection | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | {{city_1_orders}} | {{city_1_cancellations}} | {{city_1_selection}} | {{city_1_tpr}} | {{city_1_fpr}} | {{city_1_precision}} |
| Delhi | {{city_2_orders}} | {{city_2_cancellations}} | {{city_2_selection}} | {{city_2_tpr}} | {{city_2_fpr}} | {{city_2_precision}} |
| Hyderabad | {{city_3_orders}} | {{city_3_cancellations}} | {{city_3_selection}} | {{city_3_tpr}} | {{city_3_fpr}} | {{city_3_precision}} |
| Mumbai | {{city_4_orders}} | {{city_4_cancellations}} | {{city_4_selection}} | {{city_4_tpr}} | {{city_4_fpr}} | {{city_4_precision}} |
| Pune | {{city_5_orders}} | {{city_5_cancellations}} | {{city_5_selection}} | {{city_5_tpr}} | {{city_5_fpr}} | {{city_5_precision}} |

Demographic parity difference (maximum selection rate minus minimum) is {{dp}}. Equal opportunity difference (maximum TPR minus minimum) is {{eo}}. The lowest-to-highest selection ratio is {{ratio}}, {{decision}} under the 0.80 rule.

## Human oversight

The training cost minimum flags {{training_flags}} out-of-fold orders at {{cutoff}}. As an operating assumption, human calls can cover at most one quarter of those flags, or {{budget}} orders. The first higher grid value meeting this constraint is {{high_cutoff}}, with {{training_calls}} calls. Test outcomes only estimate workload and costs after both cutoffs are fixed.

| Score | Action | Orders | Per 1,000 | Error cost basis | INR per 1,000 |
| --- | --- | --- | --- | --- | --- |
| {{low}} | {{band_1_action}} | {{band_1_orders}} | {{band_1_per_1_000}} | {{band_1_error_cost_basis}} | {{band_1_inr_per_1_000}} |
| {{middle}} | {{band_2_action}} | {{band_2_orders}} | {{band_2_per_1_000}} | {{band_2_error_cost_basis}} | {{band_2_inr_per_1_000}} |
| {{high}} | {{band_3_action}} | {{band_3_orders}} | {{band_3_per_1_000}} | {{band_3_error_cost_basis}} | {{band_3_inr_per_1_000}} |

Volumes and costs are per 1,000 incoming orders. INR 120 is charged for a missed cancellation. The Part B INR 15 false-positive cost is a proxy for either contact channel. Actual message prices and the effect of contacting a customer have not been measured. Support staff should check context and respect an opt-out. A flag never authorises automatic cancellation.

## Privacy inventory

Treat source record IDs as direct lookups even though the data are synthetic. The free-text classification anticipates accidental personal details in real tickets.

| Generated file | Field | Classification | Reason |
| --- | --- | --- | --- |
| orders.csv | order_id | direct identifier | Unique record or entity lookup in the source system |
| orders.csv | customer_id | direct identifier | Unique record or entity lookup in the source system |
| orders.csv | restaurant_id | direct identifier | Unique record or entity lookup in the source system |
| orders.csv | order_ts | quasi-identifier | Linkable with other purchase or behaviour details |
| orders.csv | city | quasi-identifier | Linkable with other purchase or behaviour details |
| orders.csv | items | quasi-identifier | Linkable with other purchase or behaviour details |
| orders.csv | order_value_inr | quasi-identifier | Linkable with other purchase or behaviour details |
| orders.csv | distance_km | quasi-identifier | Linkable with other purchase or behaviour details |
| orders.csv | prep_time_min | quasi-identifier | Linkable with other purchase or behaviour details |
| orders.csv | rider_load | quasi-identifier | Linkable with other purchase or behaviour details |
| orders.csv | weather | non-identifying | Shared category, outcome or indicator alone |
| orders.csv | payment_mode | quasi-identifier | Linkable with other purchase or behaviour details |
| orders.csv | promo_used | non-identifying | Shared category, outcome or indicator alone |
| orders.csv | delivery_time_min | quasi-identifier | Linkable with other purchase or behaviour details |
| orders.csv | cancelled | non-identifying | Shared category, outcome or indicator alone |
| orders.csv | refund_issued | non-identifying | Shared category, outcome or indicator alone |
| restaurants.csv | restaurant_id | direct identifier | Unique record or entity lookup in the source system |
| restaurants.csv | cuisine | non-identifying | Shared category, outcome or indicator alone |
| restaurants.csv | rating | quasi-identifier | Linkable with other purchase or behaviour details |
| restaurants.csv | avg_prep_min | quasi-identifier | Linkable with other purchase or behaviour details |
| restaurants.csv | price_tier | non-identifying | Shared category, outcome or indicator alone |
| customers.csv | customer_id | direct identifier | Unique record or entity lookup in the source system |
| customers.csv | city | quasi-identifier | Linkable with other purchase or behaviour details |
| customers.csv | monthly_orders | quasi-identifier | Linkable with other purchase or behaviour details |
| customers.csv | avg_order_value_inr | quasi-identifier | Linkable with other purchase or behaviour details |
| customers.csv | promo_share | quasi-identifier | Linkable with other purchase or behaviour details |
| customers.csv | late_night_share | quasi-identifier | Linkable with other purchase or behaviour details |
| interactions.csv | user_id | direct identifier | Unique record or entity lookup in the source system |
| interactions.csv | restaurant_id | direct identifier | Unique record or entity lookup in the source system |
| interactions.csv | rating | quasi-identifier | Linkable with other purchase or behaviour details |
| tickets.csv | ticket_id | direct identifier | Unique record or entity lookup in the source system |
| tickets.csv | text | direct identifier | Free text may contain a name or contact detail |
| tickets.csv | category | non-identifying | Shared category, outcome or indicator alone |
| anomaly_truth.csv | order_id | direct identifier | Unique record or entity lookup in the source system |
| help_center.json | doc_id | non-identifying | Synthetic policy or benchmark content |
| help_center.json | text | non-identifying | Synthetic policy or benchmark content |
| golden_set.json | expected_doc_id | non-identifying | Synthetic policy or benchmark content |
| golden_set.json | question | non-identifying | Synthetic policy or benchmark content |

Pseudonymisation replaces an identifier with a token that can be linked back using additional information. Anonymisation removes identifiable links sufficiently to make re-identification impractical. Prediction logs omit identifiers entirely because monitoring requires no customer history and even a persistent token would link visits. Limit access and retention because timestamps can still permit linkage.

<!-- Personal analysis -->

## Draft analysis — rewrite after checking the run

With a shifted distance PSI of {{distance}}, I would check units and start retraining if significant drift persists for two windows and labelled performance also drops. I would release the replacement only after validation, fairness review and all three gates pass.

{{busy}} has the highest contact rate and {{quiet}} the lowest. Each city has only {{least}} to {{most}} cancellations, so a handful of additional misses can change the TPR gap. I would review samples of flagged and missed orders in every city before changing the contact policy. This uses staff time but helps distinguish a systematic problem from sampling variation.
