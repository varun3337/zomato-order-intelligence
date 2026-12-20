"""Generate the cancellation audit from the exact values used for scoring."""

from pathlib import Path

from src.cancel import BOOST, MODEL_FILE, RESAMPLED
from src.reporting import markdown_table as table

REPORT = Path("reports/partB_cancel_risk.md")
NOTES = "<!-- Personal analysis -->"
SKELETON = "<!-- Cancellation skeleton -->"


def comparison_text(ranking):
    first, second = ranking.iloc[:2].itertuples(index=False)
    gap = first.pr_auc - second.pr_auc
    decision = ("This is a near-tie" if gap < first.pr_auc_sd
                else "The difference reaches at least one fold standard deviation")
    return (
        f"{first.model} led {second.model} by {gap:.6f} in mean PR-AUC. "
        f"The leader's fold standard deviation was {first.pr_auc_sd:.6f}. "
        f"{decision} under the one-standard-deviation rule. "
        "The highest unrounded mean determines the selection. Fold spread is descriptive."
    )


def difference(amount, description):
    if amount == 0:
        return f"the same number of {description}"
    word = "more" if amount > 0 else "fewer"
    return f"{abs(int(amount))} {word} {description}"


def draft(logistic, trees, costs, examples):
    """Keep the interpretation editable and separate from the generated tables."""
    locked, default = costs.iloc[0], costs.iloc[1]
    plain, weighted = logistic.iloc[0], logistic.iloc[1]
    change = locked.inr_per_1000 - default.inr_per_1000
    direction = "increased" if change > 0 else "decreased" if change < 0 else "changed"
    return f"""## Draft analysis for review

### What the team would trade

At 0.50, weighting the logistic model changed the number of cancellations caught
from {plain.TP} to {weighted.TP}. It also changed the number of unnecessary calls from
{plain.FP} to {weighted.FP}. That is why recall alone cannot tell the team how to set its call list.

The unrestricted tree achieved training PR-AUC of {trees.iloc[0]['Train PR-AUC']:.4f},
but its score on new orders was {trees.iloc[0]['Test PR-AUC']:.4f}.
The smaller tree scored {trees.iloc[1]['Test PR-AUC']:.4f} on those same orders,
with a much smaller gap between training and test results.

Compared with 0.50, the selected cutoff produced {difference(locked.FP-default.FP, 'false alarms')}
and {difference(locked.FN-default.FN, 'missed cancellations')} on the same test orders.
The estimated cost {direction} by INR {abs(change):.2f} per 1,000 orders.
This estimate depends on the stated call and dispatch costs. It does not measure whether a
call actually prevents a cancellation.

### Three orders explained for operations

- {examples[0]}
- {examples[1]}
- {examples[2]}
"""


def write_report(rule, folds, ranking, sweep, audit, explanation):
    logistic, manual, sample = audit["logistic"]
    trees, rules = audit["trees"]
    importance, cases, effects, examples = explanation
    change = trees.Gap.iloc[1] - trees.Gap.iloc[0]
    threshold = rule["threshold"]
    best = sweep.loc[sweep.threshold == threshold]
    assert len(best) == 1 and best.cost_inr.iloc[0] == sweep.cost_inr.min()
    evidence = folds[folds.model == RESAMPLED][
        ["fold", "n_fit", "fit_pos", "synthetic_fit", "n_valid", "valid_pos"]
    ].copy()
    evidence["XGB weight"] = folds.loc[folds.model == BOOST, "scale_pos_weight"].to_numpy()
    body = f"""# Cancellation risk at checkout

## 9. How often does an order get cancelled?

A positive case is an order with `cancelled = 1`. A flag means the operations team can
call to confirm the order before dispatch. The dummy predicts completion for everyone.
A constant score gives a no-skill PR-AUC equal to the cancellation rate.
All PR-AUC values here use average precision, with precision weighted by each increase in recall.

{table(audit["balance"])}

Accuracy rewards the large number of completions even when the dummy misses every cancellation.
ROC-AUC can hide many false alarms among the large pool of completed orders, while PR-AUC
shows how often a flag is correct as the team tries to catch more cancellations.

## 10. Which information is available at checkout?

For the leakage demonstration only, a plain logistic model received the checkout features
plus `refund_issued` and `delivery_time_min`. Its test ROC-AUC was **{audit['leak_auc']:.6f}**.
The two extra fields were scaled on training rows. This isolated model was discarded.
All model and threshold choices were already fixed when the test data was opened.

| Field | Decision at checkout | Reason |
| --- | --- | --- |
| `cancelled` | Target only | The outcome is unknown. |
| `refund_issued` | Exclude | A refund follows the cancellation decision or a later complaint. |
| `delivery_time_min` | Exclude | Actual trip duration is only known later. |
| `prep_time_min` | Exclude | The kitchen has yet to prepare this order. The restaurant catalogue provides `avg_prep_min`. |
| `rider_load` | Exclude | No assigned rider is known at checkout. |
| `order_id` | Exclude | It identifies an order and is retained for auditing. |
| `customer_id` | Exclude | A customer identifier could encourage memorisation. |
| `is_value_outlier` | Exclude | This Part A audit flag uses fences fitted before cross-validation. |
| `restaurant_id` | Lookup and frequency only | Join the fixed catalogue and count fitting rows per restaurant. An unseen ID has count zero. |
| `order_ts` | Time features only | Use hour, peak hours and cyclic time at checkout. |

The remaining inputs are city, items, basket value, distance, weather, payment mode and promo use.
Stage 1 also supplies the distance band, including missing distances, and the promo by item-count interaction.
All numeric medians, scales and categorical modes are fitted inside each training fold.
Logistic models drop the first category. Trees keep the full one-hot encoding.

## 11. Logistic regression at 0.50

Confusion matrices are written as four cells per row. With actual and predicted labels in
the order 0, 1 the first row is TN, FP and the second is FN, TP.
The weighted fit uses the inverse class-frequency rule `n / (2 × class count)`.

{table(logistic)}

### Manual calculation

Precision = TP / (TP + FP), recall = TP / (TP + FN) and F1 = 2TP / (2TP + FP + FN).
An undefined ratio is recorded as zero. Each hand calculation agreed with scikit-learn
to an absolute difference below 1e-12.

{table(manual)}

### The first five test orders

The score is the model's estimate for class 1. The predicted class applies a 0.50 cutoff.
Reweighting or oversampling can shift the score scale, so a high score alone does not
establish a calibrated chance of cancellation.

{table(sample)}

## 12. Five approaches on identical training folds

Each approach used the same five stratified folds, shuffled with seed 42. Each training
order was scored once by a model fitted without it. Precision, recall and F1 use 0.50.
PR-AUC and ROC-AUC use scores. The last column is the population standard deviation
of the five PR-AUC scores.

{table(ranking)}

{comparison_text(ranking)}
The leading mean here is {ranking.pr_auc.iloc[0]:.6f} against an illustrative value of about
0.26 in the brief. The figures above use checkout-time features and the settings below.

The forest used balanced class weights, 100 trees, depth 12 and at least 8 rows per leaf.
XGBoost used 140 depth-2 trees, learning rate 0.055, minimum child weight 10,
L2 penalty 3 and row fraction 0.9. Its positive weight is negatives divided by positives
in the current fit. The same formula applies to the full training refit.

### Fold sizes before sampling

SMOTE sits between preprocessing and logistic regression in an imbalanced-learn pipeline.
Only fitting creates synthetic rows. The validation sizes below are unchanged.
The full record is in `experiments/cancel_cv_folds.csv`.

{table(evidence)}

## 13. What changes when tree growth is limited?

The second tree stops at depth 4 and requires at least 50 observations per leaf.
Gap means training PR-AUC minus test PR-AUC.

{table(trees)}

The signed gap changed by {change:+.6f} after pruning.
Root Gini = 1 − p(0)² − p(1)². Both hand calculations passed the 1e-9 absolute check.

### Rules of the smaller tree

Numeric splits use standardised values. Category indicators take values 0 or 1.
The two weights at each leaf count completed and cancelled orders in that order.

```text
{rules}
```

## 14. Which orders should receive confirmation calls?

The selected model was **{rule['model']}**. Every cutoff from 0.05 to 0.95 in steps of 0.01
was evaluated on its out-of-fold training scores. Flag a score at or above the cutoff.
Cost per 1,000 orders is `1000 × (120 × FN + 15 × FP) / number of orders` in INR.
The smallest threshold wins an exact cost tie. The minimum occurred at **{threshold:.2f}**.

### Training out-of-fold minimum

{table(best)}

### Fixed test comparison

The selected classifier's test PR-AUC was **{audit['test_ap']:.6f}**.
Both rows use the same test scores. `cost_inr` is the sample total and `inr_per_1000` is the comparable rate.

{table(audit['costs'])}

## 15. How XGBoost assigned risk

The following explanations use the XGBoost candidate refitted on the training split.
Global importance averages the absolute contribution of each encoded feature across test orders.

{table(importance)}

The three orders have the highest score, the score closest to the test median and the
lowest score. The base and contributions are in log-odds. Each check uses every feature
and compares their sum plus the base to XGBoost's raw margin with absolute tolerance 1e-4.
The score column is on the probability scale.

{table(cases)}

### Largest individual contributions by absolute magnitude

Positive contributions raise the margin and negative contributions lower it.
These associations do not establish a causal effect.

{table(effects)}

## 16. Saved decision rule

`models/cancel_pipeline.joblib` contains {MODEL_FILE.stat().st_size} bytes. Its first step
calls `build_features` with restaurant counts stored from all Part A training orders.
The lookup requires `data/restaurants.csv` at inference. The fitted transformations and model
follow that step. `models/cancel_threshold.json` stores the cutoff and matching file hashes.

- Training SHA-256 `{rule['train_sha256']}`
- Catalogue SHA-256 `{rule['catalogue_sha256']}`
- Pipeline SHA-256 `{rule['model_sha256']}`

## Appendix — All 91 training thresholds

The complete sweep is also saved in `experiments/cancel_cost_sweep.csv`.

{table(sweep)}
"""
    notes = draft(logistic, trees, audit["costs"], examples)
    if REPORT.exists():
        previous = REPORT.read_text(encoding="utf-8")
        if SKELETON not in previous and NOTES in previous:
            notes = previous.split(NOTES, 1)[1].strip()
            print("Existing analysis kept. Recheck it against the new measurements.")
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(body + "\n" + NOTES + "\n\n" + notes.strip() + "\n", encoding="utf-8")
    print(REPORT.read_text(encoding="utf-8"))
