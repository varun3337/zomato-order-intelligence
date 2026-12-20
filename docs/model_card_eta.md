# Delivery time model card

## Intended use

Estimate delivery minutes at checkout.

{{eta_name}} · version {{eta_version}}

## Training and evaluation

The synthetic Part A stratified split contains {{training}} training and {{test}} held-out orders. Preprocessing and selection used training data. Inputs describe checkout, with restaurant attributes and frequency counts. The service uses the stored pipeline. Test metrics below cover the entire split and each city. PR-AUC means average precision for the cancellation model.

| City | Orders | RMSE (min) | MAE (min) | R² |
| --- | --- | --- | --- | --- |
| Overall | {{eta_1_orders}} | {{eta_1_rmse_min}} | {{eta_1_mae_min}} | {{eta_1_r}} |
| Bengaluru | {{eta_2_orders}} | {{eta_2_rmse_min}} | {{eta_2_mae_min}} | {{eta_2_r}} |
| Delhi | {{eta_3_orders}} | {{eta_3_rmse_min}} | {{eta_3_mae_min}} | {{eta_3_r}} |
| Hyderabad | {{eta_4_orders}} | {{eta_4_rmse_min}} | {{eta_4_mae_min}} | {{eta_4_r}} |
| Mumbai | {{eta_5_orders}} | {{eta_5_rmse_min}} | {{eta_5_mae_min}} | {{eta_5_r}} |
| Pune | {{eta_6_orders}} | {{eta_6_rmse_min}} | {{eta_6_mae_min}} | {{eta_6_r}} |

## Limitations

Missing distance and unseen traffic conditions can increase error. The estimate excludes actual kitchen time and rider load.

## Ethical considerations

Show uncertainty to customers. Never use this estimate to penalise riders.
