# Cancellation risk model card

## Intended use

Prioritise confirmation at a score of {{cutoff}} using the training cost sweep.

{{cancel_name}} · version {{cancel_version}}

## Training and evaluation

The synthetic Part A stratified split contains {{training}} training and {{test}} held-out orders. Preprocessing and selection used training data. Inputs describe checkout, with restaurant attributes and frequency counts. The service uses the stored pipeline. Test metrics below cover the entire split and each city. PR-AUC means average precision for the cancellation model.

| City | Orders | Cancellations | PR-AUC | Recall | Precision | INR per 1,000 |
| --- | --- | --- | --- | --- | --- | --- |
| Overall | {{cancel_1_orders}} | {{cancel_1_cancellations}} | {{cancel_1_pr_auc}} | {{cancel_1_recall}} | {{cancel_1_precision}} | {{cancel_1_inr_per_1_000}} |
| Bengaluru | {{cancel_2_orders}} | {{cancel_2_cancellations}} | {{cancel_2_pr_auc}} | {{cancel_2_recall}} | {{cancel_2_precision}} | {{cancel_2_inr_per_1_000}} |
| Delhi | {{cancel_3_orders}} | {{cancel_3_cancellations}} | {{cancel_3_pr_auc}} | {{cancel_3_recall}} | {{cancel_3_precision}} | {{cancel_3_inr_per_1_000}} |
| Hyderabad | {{cancel_4_orders}} | {{cancel_4_cancellations}} | {{cancel_4_pr_auc}} | {{cancel_4_recall}} | {{cancel_4_precision}} | {{cancel_4_inr_per_1_000}} |
| Mumbai | {{cancel_5_orders}} | {{cancel_5_cancellations}} | {{cancel_5_pr_auc}} | {{cancel_5_recall}} | {{cancel_5_precision}} | {{cancel_5_inr_per_1_000}} |
| Pune | {{cancel_6_orders}} | {{cancel_6_cancellations}} | {{cancel_6_pr_auc}} | {{cancel_6_recall}} | {{cancel_6_precision}} | {{cancel_6_inr_per_1_000}} |

## Limitations

Rare cancellations make recall unstable in small groups. Weighted training can affect probability calibration.

## Ethical considerations

Avoid automatic rejection and audit differences in contact rates across cities.
