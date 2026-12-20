# Cancellation risk at checkout

## 9. How often does an order get cancelled?

A positive case is an order with `cancelled = 1`. A flag means the operations team can
call to confirm the order before dispatch. The dummy predicts completion for everyone.
A constant score gives a no-skill PR-AUC equal to the cancellation rate.
All PR-AUC values here use average precision, with precision weighted by each increase in recall.

| Split | Orders | Completed | Cancelled | Dummy accuracy | No-skill PR-AUC |
| --- | --- | --- | --- | --- | --- |
| Train | 9568 | 8942 | 626 | 0.934574 | 0.065426 |
| Test | 2392 | 2235 | 157 | 0.934365 | 0.065635 |

Accuracy rewards the large number of completions even when the dummy misses every cancellation.
ROC-AUC can hide many false alarms among the large pool of completed orders, while PR-AUC
shows how often a flag is correct as the team tries to catch more cancellations.

## 10. Which information is available at checkout?

For the leakage demonstration only, a plain logistic model received the checkout features
plus `refund_issued` and `delivery_time_min`. Its test ROC-AUC was **0.997586**.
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

| Model | TN | FP | FN | TP | precision | recall | f1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 2232 | 3 | 150 | 7 | 0.7 | 0.044586 | 0.083832 | 0.761151 |
| Weighted logistic | 1601 | 634 | 48 | 109 | 0.146703 | 0.694268 | 0.242222 | 0.763673 |

### Manual calculation

Precision = TP / (TP + FP), recall = TP / (TP + FN) and F1 = 2TP / (2TP + FP + FN).
An undefined ratio is recorded as zero. Each hand calculation agreed with scikit-learn
to an absolute difference below 1e-12.

| Model | precision | recall | f1 | Agreement |
| --- | --- | --- | --- | --- |
| Logistic | 0.7 | 0.044586 | 0.083832 | PASS |
| Weighted logistic | 0.146703 | 0.694268 | 0.242222 | PASS |

### The first five test orders

The score is the model's estimate for class 1. The predicted class applies a 0.50 cutoff.
Reweighting or oversampling can shift the score scale, so a high score alone does not
establish a calibrated chance of cancellation.

| order_id | cancelled | Logistic p(1) | Logistic class | Weighted logistic p(1) | Weighted logistic class |
| --- | --- | --- | --- | --- | --- |
| 100376 | 0 | 0.034979 | 0 | 0.299296 | 0 |
| 105045 | 0 | 0.036395 | 0 | 0.346123 | 0 |
| 105272 | 0 | 0.021063 | 0 | 0.195001 | 0 |
| 104708 | 0 | 0.019375 | 0 | 0.213463 | 0 |
| 101619 | 1 | 0.141101 | 0 | 0.700733 | 1 |

## 12. Five approaches on identical training folds

Each approach used the same five stratified folds, shuffled with seed 42. Each training
order was scored once by a model fitted without it. Precision, recall and F1 use 0.50.
PR-AUC and ROC-AUC use scores. The last column is the population standard deviation
of the five PR-AUC scores.

| model | precision | recall | f1 | pr_auc | roc_auc | pr_auc_sd |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.145119 | 0.656495 | 0.237651 | 0.221458 | 0.755551 | 0.022093 |
| Logistic | 0.296667 | 0.012775 | 0.02443 | 0.206452 | 0.741237 | 0.019313 |
| Weighted forest | 0.233413 | 0.279543 | 0.25386 | 0.198377 | 0.739658 | 0.020001 |
| SMOTE + logistic | 0.135504 | 0.635771 | 0.223316 | 0.197879 | 0.737209 | 0.01872 |
| Weighted logistic | 0.137141 | 0.650133 | 0.226428 | 0.19551 | 0.739255 | 0.019603 |

XGBoost led Logistic by 0.015006 in mean PR-AUC. The leader's fold standard deviation was 0.022093. This is a near-tie under the one-standard-deviation rule. The highest unrounded mean determines the selection. Fold spread is descriptive.
The leading mean here is 0.221458 against an illustrative value of about
0.26 in the brief. The figures above use checkout-time features and the settings below.

The forest used balanced class weights, 100 trees, depth 12 and at least 8 rows per leaf.
XGBoost used 140 depth-2 trees, learning rate 0.055, minimum child weight 10,
L2 penalty 3 and row fraction 0.9. Its positive weight is negatives divided by positives
in the current fit. The same formula applies to the full training refit.

### Fold sizes before sampling

SMOTE sits between preprocessing and logistic regression in an imbalanced-learn pipeline.
Only fitting creates synthetic rows. The validation sizes below are unchanged.
The full record is in `experiments/cancel_cv_folds.csv`.

| fold | n_fit | fit_pos | synthetic_fit | n_valid | valid_pos | XGB weight |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 7654 | 501 | 6652 | 1914 | 125 | 14.277445 |
| 2 | 7654 | 501 | 6652 | 1914 | 125 | 14.277445 |
| 3 | 7654 | 500 | 6654 | 1914 | 126 | 14.308 |
| 4 | 7655 | 501 | 6653 | 1913 | 125 | 14.279441 |
| 5 | 7655 | 501 | 6653 | 1913 | 125 | 14.279441 |

## 13. What changes when tree growth is limited?

The second tree stops at depth 4 and requires at least 50 observations per leaf.
Gap means training PR-AUC minus test PR-AUC.

| Tree | Depth | Train PR-AUC | Test PR-AUC | Gap | Hand Gini | Root Gini |
| --- | --- | --- | --- | --- | --- | --- |
| Unrestricted | 25 | 1 | 0.076587 | 0.923413 | 0.122291609574 | 0.122291609574 |
| Pre-pruned | 4 | 0.188551 | 0.200076 | -0.011525 | 0.122291609574 | 0.122291609574 |

The signed gap changed by -0.934939 after pruning.
Root Gini = 1 − p(0)² − p(1)². Both hand calculations passed the 1e-9 absolute check.

### Rules of the smaller tree

Numeric splits use standardised values. Category indicators take values 0 or 1.
The two weights at each leaf count completed and cancelled orders in that order.

```text
|--- distance_km <= 1.5172
|   |--- payment_mode_cod <= 0.5000
|   |   |--- order_value_inr <= 0.0208
|   |   |   |--- distance_km <= 0.2669
|   |   |   |   |--- weights: [3914.0000, 80.0000] class: 0
|   |   |   |--- distance_km >  0.2669
|   |   |   |   |--- weights: [1267.0000, 63.0000] class: 0
|   |   |--- order_value_inr >  0.0208
|   |   |   |--- weather_heavy_rain <= 0.5000
|   |   |   |   |--- weights: [1514.0000, 108.0000] class: 0
|   |   |   |--- weather_heavy_rain >  0.5000
|   |   |   |   |--- weights: [129.0000, 28.0000] class: 0
|   |--- payment_mode_cod >  0.5000
|   |   |--- order_value_inr <= 0.0491
|   |   |   |--- order_value_inr <= -0.0966
|   |   |   |   |--- weights: [840.0000, 64.0000] class: 0
|   |   |   |--- order_value_inr >  -0.0966
|   |   |   |   |--- weights: [388.0000, 61.0000] class: 0
|   |   |--- order_value_inr >  0.0491
|   |   |   |--- price_tier <= 0.7513
|   |   |   |   |--- weights: [167.0000, 42.0000] class: 0
|   |   |   |--- price_tier >  0.7513
|   |   |   |   |--- weights: [73.0000, 36.0000] class: 0
|--- distance_km >  1.5172
|   |--- weather_heavy_rain <= 0.5000
|   |   |--- order_value_inr <= -0.1488
|   |   |   |--- order_value_inr <= -0.2971
|   |   |   |   |--- weights: [70.0000, 1.0000] class: 0
|   |   |   |--- order_value_inr >  -0.2971
|   |   |   |   |--- weights: [222.0000, 32.0000] class: 0
|   |   |--- order_value_inr >  -0.1488
|   |   |   |--- payment_mode_cod <= 0.5000
|   |   |   |   |--- weights: [276.0000, 59.0000] class: 0
|   |   |   |--- payment_mode_cod >  0.5000
|   |   |   |   |--- weights: [46.0000, 28.0000] class: 0
|   |--- weather_heavy_rain >  0.5000
|   |   |--- weights: [36.0000, 24.0000] class: 0
```

## 14. Which orders should receive confirmation calls?

The selected model was **XGBoost**. Every cutoff from 0.05 to 0.95 in steps of 0.01
was evaluated on its out-of-fold training scores. Flag a score at or above the cutoff.
Cost per 1,000 orders is `1000 × (120 × FN + 15 × FP) / number of orders` in INR.
The smallest threshold wins an exact cost tie. The minimum occurred at **0.66**.

### Training out-of-fold minimum

| threshold | TN | FP | FN | TP | precision | recall | cost_inr | inr_per_1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.66 | 8072 | 870 | 375 | 251 | 0.223907 | 0.400958 | 58050 | 6067.098662 |

### Fixed test comparison

The selected classifier's test PR-AUC was **0.264099**.
Both rows use the same test scores. `cost_inr` is the sample total and `inr_per_1000` is the comparable rate.

| Rule | threshold | TN | FP | FN | TP | precision | recall | cost_inr | inr_per_1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Locked | 0.66 | 1995 | 240 | 88 | 69 | 0.223301 | 0.43949 | 14160 | 5919.732441 |
| Default | 0.5 | 1643 | 592 | 55 | 102 | 0.146974 | 0.649682 | 15480 | 6471.571906 |

## 15. How XGBoost assigned risk

The following explanations use the XGBoost candidate refitted on the training split.
Global importance averages the absolute contribution of each encoded feature across test orders.

| Feature | Mean absolute SHAP |
| --- | --- |
| distance_km | 0.422989 |
| payment_mode_cod | 0.421035 |
| order_value_inr | 0.391624 |
| promo_used | 0.182977 |
| weather_heavy_rain | 0.145983 |

The three orders have the highest score, the score closest to the test median and the
lowest score. The base and contributions are in log-odds. Each check uses every feature
and compares their sum plus the base to XGBoost's raw margin with absolute tolerance 1e-4.
The score column is on the probability scale.

| Case | Order | Score | Base | All SHAP | Base + all SHAP | Raw margin | Absolute error | Check |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Highest | 107570 | 0.94248116 | 0.020982616 | 2.775419208 | 2.796401824 | 2.796402693 | 8.6886575e-07 | PASS |
| Near median | 105029 | 0.36362359 | 0.020982616 | -0.580653628 | -0.559671013 | -0.559670985 | 2.7939677e-08 | PASS |
| Lowest | 108288 | 0.06479885 | 0.020982616 | -2.690455852 | -2.669473236 | -2.669473648 | 4.1193562e-07 | PASS |

### Largest individual contributions by absolute magnitude

Positive contributions raise the margin and negative contributions lower it.
These associations do not establish a causal effect.

| Order | Feature | Signed SHAP |
| --- | --- | --- |
| 107570 | distance_km | +0.8950219 |
| 107570 | weather_heavy_rain | +0.7133507 |
| 107570 | payment_mode_cod | +0.5926371 |
| 105029 | order_value_inr | +0.7667959 |
| 105029 | promo_used | -0.3897603 |
| 105029 | payment_mode_cod | -0.3826497 |
| 108288 | order_value_inr | -1.0517300 |
| 108288 | distance_km | -0.4606792 |
| 108288 | payment_mode_cod | -0.3591253 |

## 16. Saved decision rule

`models/cancel_pipeline.joblib` contains 19582 bytes. Its first step
calls `build_features` with restaurant counts stored from all Part A training orders.
The lookup requires `data/restaurants.csv` at inference. The fitted transformations and model
follow that step. `models/cancel_threshold.json` stores the cutoff and matching file hashes.

- Training SHA-256 `243f86b5baad4ccab41afab96bfb682413cedcd3d7280077672829f4a610c0c6`
- Catalogue SHA-256 `f72e23b27c5521a982e62f865a46e6a28c41c2af04d6e39a4904aa2c5b8c2631`
- Pipeline SHA-256 `71e5fa4fcb2e4bb37f8435900bc827c7e1973531787ce775d4f3dd463c40d45b`

## Appendix — All 91 training thresholds

The complete sweep is also saved in `experiments/cancel_cost_sweep.csv`.

| threshold | TN | FP | FN | TP | precision | recall | cost_inr | inr_per_1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.05 | 0 | 8942 | 0 | 626 | 0.065426 | 1 | 134130 | 14018.603679 |
| 0.06 | 0 | 8942 | 0 | 626 | 0.065426 | 1 | 134130 | 14018.603679 |
| 0.07 | 3 | 8939 | 0 | 626 | 0.065447 | 1 | 134085 | 14013.900502 |
| 0.08 | 10 | 8932 | 1 | 625 | 0.065397 | 0.998403 | 134100 | 14015.468227 |
| 0.09 | 24 | 8918 | 1 | 625 | 0.065493 | 0.998403 | 133890 | 13993.520067 |
| 0.1 | 62 | 8880 | 1 | 625 | 0.065755 | 0.998403 | 133320 | 13933.946488 |
| 0.11 | 103 | 8839 | 1 | 625 | 0.06604 | 0.998403 | 132705 | 13869.669732 |
| 0.12 | 160 | 8782 | 1 | 625 | 0.06644 | 0.998403 | 131850 | 13780.309365 |
| 0.13 | 237 | 8705 | 4 | 622 | 0.066688 | 0.99361 | 131055 | 13697.2199 |
| 0.14 | 357 | 8585 | 5 | 621 | 0.067456 | 0.992013 | 129375 | 13521.634615 |
| 0.15 | 507 | 8435 | 5 | 621 | 0.068573 | 0.992013 | 127125 | 13286.475753 |
| 0.16 | 666 | 8276 | 8 | 618 | 0.069485 | 0.98722 | 125100 | 13074.832776 |
| 0.17 | 844 | 8098 | 11 | 615 | 0.070584 | 0.982428 | 122790 | 12833.40301 |
| 0.18 | 1066 | 7876 | 15 | 611 | 0.071992 | 0.976038 | 119940 | 12535.535117 |
| 0.19 | 1279 | 7663 | 17 | 609 | 0.073622 | 0.972843 | 116985 | 12226.693144 |
| 0.2 | 1490 | 7452 | 23 | 603 | 0.07486 | 0.963259 | 114540 | 11971.153846 |
| 0.21 | 1718 | 7224 | 28 | 598 | 0.076451 | 0.955272 | 111720 | 11676.421405 |
| 0.22 | 1929 | 7013 | 32 | 594 | 0.078086 | 0.948882 | 109035 | 11395.798495 |
| 0.23 | 2148 | 6794 | 36 | 590 | 0.079902 | 0.942492 | 106230 | 11102.633779 |
| 0.24 | 2378 | 6564 | 40 | 586 | 0.081958 | 0.936102 | 103260 | 10792.22408 |
| 0.25 | 2600 | 6342 | 44 | 582 | 0.084055 | 0.929712 | 100410 | 10494.356187 |
| 0.26 | 2826 | 6116 | 53 | 573 | 0.085663 | 0.915335 | 98100 | 10252.926421 |
| 0.27 | 3020 | 5922 | 64 | 562 | 0.086675 | 0.897764 | 96510 | 10086.747492 |
| 0.28 | 3206 | 5736 | 70 | 556 | 0.088366 | 0.888179 | 94440 | 9870.401338 |
| 0.29 | 3364 | 5578 | 71 | 555 | 0.090494 | 0.886581 | 92190 | 9635.242475 |
| 0.3 | 3562 | 5380 | 75 | 551 | 0.092902 | 0.880192 | 89700 | 9375 |
| 0.31 | 3750 | 5192 | 81 | 545 | 0.094997 | 0.870607 | 87600 | 9155.518395 |
| 0.32 | 3935 | 5007 | 87 | 539 | 0.097187 | 0.861022 | 85545 | 8940.739967 |
| 0.33 | 4127 | 4815 | 93 | 533 | 0.099663 | 0.851438 | 83385 | 8714.987458 |
| 0.34 | 4312 | 4630 | 98 | 528 | 0.102365 | 0.84345 | 81210 | 8487.667224 |
| 0.35 | 4484 | 4458 | 102 | 524 | 0.105179 | 0.837061 | 79110 | 8268.185619 |
| 0.36 | 4628 | 4314 | 109 | 517 | 0.107017 | 0.825879 | 77790 | 8130.225753 |
| 0.37 | 4770 | 4172 | 113 | 513 | 0.109498 | 0.819489 | 76140 | 7957.77592 |
| 0.38 | 4923 | 4019 | 120 | 506 | 0.111823 | 0.808307 | 74685 | 7805.706522 |
| 0.39 | 5056 | 3886 | 122 | 504 | 0.114806 | 0.805112 | 72930 | 7622.282609 |
| 0.4 | 5169 | 3773 | 132 | 494 | 0.115772 | 0.789137 | 72435 | 7570.547659 |
| 0.41 | 5297 | 3645 | 141 | 485 | 0.117433 | 0.77476 | 71595 | 7482.755017 |
| 0.42 | 5417 | 3525 | 149 | 477 | 0.11919 | 0.761981 | 70755 | 7394.962375 |
| 0.43 | 5560 | 3382 | 157 | 469 | 0.121787 | 0.749201 | 69570 | 7271.11204 |
| 0.44 | 5702 | 3240 | 164 | 462 | 0.124797 | 0.738019 | 68280 | 7136.287625 |
| 0.45 | 5854 | 3088 | 173 | 453 | 0.12793 | 0.723642 | 67080 | 7010.869565 |
| 0.46 | 5991 | 2951 | 182 | 444 | 0.130781 | 0.709265 | 66105 | 6908.967391 |
| 0.47 | 6149 | 2793 | 189 | 437 | 0.135294 | 0.698083 | 64575 | 6749.059365 |
| 0.48 | 6283 | 2659 | 194 | 432 | 0.139761 | 0.690096 | 63165 | 6601.693144 |
| 0.49 | 6396 | 2546 | 202 | 424 | 0.142761 | 0.677316 | 62430 | 6524.874582 |
| 0.5 | 6519 | 2423 | 215 | 411 | 0.145025 | 0.65655 | 62145 | 6495.087793 |
| 0.51 | 6637 | 2305 | 219 | 407 | 0.150074 | 0.65016 | 60855 | 6360.263378 |
| 0.52 | 6740 | 2202 | 229 | 397 | 0.152751 | 0.634185 | 60510 | 6324.205686 |
| 0.53 | 6845 | 2097 | 239 | 387 | 0.155797 | 0.618211 | 60135 | 6285.012542 |
| 0.54 | 6944 | 1998 | 255 | 371 | 0.156606 | 0.592652 | 60570 | 6330.476589 |
| 0.55 | 7037 | 1905 | 267 | 359 | 0.158569 | 0.573482 | 60615 | 6335.179766 |
| 0.56 | 7159 | 1783 | 277 | 349 | 0.163696 | 0.557508 | 59985 | 6269.335284 |
| 0.57 | 7280 | 1662 | 290 | 336 | 0.168168 | 0.536741 | 59730 | 6242.683946 |
| 0.58 | 7372 | 1570 | 300 | 326 | 0.171941 | 0.520767 | 59550 | 6223.871237 |
| 0.59 | 7462 | 1480 | 316 | 310 | 0.173184 | 0.495208 | 60120 | 6283.444816 |
| 0.6 | 7552 | 1390 | 324 | 302 | 0.178487 | 0.482428 | 59730 | 6242.683946 |
| 0.61 | 7651 | 1291 | 332 | 294 | 0.185489 | 0.469649 | 59205 | 6187.813545 |
| 0.62 | 7742 | 1200 | 338 | 288 | 0.193548 | 0.460064 | 58560 | 6120.401338 |
| 0.63 | 7831 | 1111 | 350 | 276 | 0.198991 | 0.440895 | 58665 | 6131.375418 |
| 0.64 | 7910 | 1032 | 360 | 266 | 0.204931 | 0.42492 | 58680 | 6132.943144 |
| 0.65 | 7995 | 947 | 370 | 256 | 0.212801 | 0.408946 | 58605 | 6125.104515 |
| 0.66 | 8072 | 870 | 375 | 251 | 0.223907 | 0.400958 | 58050 | 6067.098662 |
| 0.67 | 8127 | 815 | 384 | 242 | 0.22895 | 0.386581 | 58305 | 6093.75 |
| 0.68 | 8208 | 734 | 396 | 230 | 0.238589 | 0.367412 | 58530 | 6117.265886 |
| 0.69 | 8256 | 686 | 405 | 221 | 0.24366 | 0.353035 | 58890 | 6154.891304 |
| 0.7 | 8312 | 630 | 412 | 214 | 0.253555 | 0.341853 | 58890 | 6154.891304 |
| 0.71 | 8372 | 570 | 425 | 201 | 0.2607 | 0.321086 | 59550 | 6223.871237 |
| 0.72 | 8437 | 505 | 440 | 186 | 0.269175 | 0.297125 | 60375 | 6310.096154 |
| 0.73 | 8481 | 461 | 450 | 176 | 0.276295 | 0.28115 | 60915 | 6366.534281 |
| 0.74 | 8531 | 411 | 461 | 165 | 0.286458 | 0.263578 | 61485 | 6426.10786 |
| 0.75 | 8583 | 359 | 477 | 149 | 0.293307 | 0.238019 | 62625 | 6545.255017 |
| 0.76 | 8627 | 315 | 487 | 139 | 0.306167 | 0.222045 | 63165 | 6601.693144 |
| 0.77 | 8669 | 273 | 500 | 126 | 0.315789 | 0.201278 | 64095 | 6698.89214 |
| 0.78 | 8710 | 232 | 514 | 112 | 0.325581 | 0.178914 | 65160 | 6810.200669 |
| 0.79 | 8736 | 206 | 525 | 101 | 0.32899 | 0.161342 | 66090 | 6907.399666 |
| 0.8 | 8779 | 163 | 533 | 93 | 0.363281 | 0.148562 | 66405 | 6940.321906 |
| 0.81 | 8810 | 132 | 546 | 80 | 0.377358 | 0.127796 | 67500 | 7054.765886 |
| 0.82 | 8835 | 107 | 563 | 63 | 0.370588 | 0.100639 | 69165 | 7228.783445 |
| 0.83 | 8856 | 86 | 575 | 51 | 0.372263 | 0.08147 | 70290 | 7346.362876 |
| 0.84 | 8876 | 66 | 582 | 44 | 0.4 | 0.070288 | 70830 | 7402.801003 |
| 0.85 | 8893 | 49 | 588 | 38 | 0.436782 | 0.060703 | 71295 | 7451.400502 |
| 0.86 | 8904 | 38 | 595 | 31 | 0.449275 | 0.049521 | 71970 | 7521.948161 |
| 0.87 | 8917 | 25 | 601 | 25 | 0.5 | 0.039936 | 72495 | 7576.818562 |
| 0.88 | 8927 | 15 | 612 | 14 | 0.482759 | 0.022364 | 73665 | 7699.101171 |
| 0.89 | 8933 | 9 | 617 | 9 | 0.5 | 0.014377 | 74175 | 7752.403846 |
| 0.9 | 8938 | 4 | 623 | 3 | 0.428571 | 0.004792 | 74820 | 7819.816054 |
| 0.91 | 8938 | 4 | 624 | 2 | 0.333333 | 0.003195 | 74940 | 7832.35786 |
| 0.92 | 8938 | 4 | 626 | 0 | 0 | 0 | 75180 | 7857.441472 |
| 0.93 | 8941 | 1 | 626 | 0 | 0 | 0 | 75135 | 7852.738294 |
| 0.94 | 8942 | 0 | 626 | 0 | 0 | 0 | 75120 | 7851.170569 |
| 0.95 | 8942 | 0 | 626 | 0 | 0 | 0 | 75120 | 7851.170569 |

<!-- Personal analysis -->

## Draft analysis for review

### What the team would trade

At 0.50, weighting the logistic model changed the number of cancellations caught
from 7 to 109. It also changed the number of unnecessary calls from
3 to 634. That is why recall alone cannot tell the team how to set its call list.

The unrestricted tree achieved training PR-AUC of 1.0000,
but its score on new orders was 0.0766.
The smaller tree scored 0.2001 on those same orders,
with a much smaller gap between training and test results.

Compared with 0.50, the selected cutoff produced 352 fewer false alarms
and 33 more missed cancellations on the same test orders.
The estimated cost decreased by INR 551.84 per 1,000 orders.
This estimate depends on the stated call and dispatch costs. It does not measure whether a
call actually prevents a cancellation.

### Three orders explained for operations

- For order 107570, the 10.66 km trip and heavy rain both raised the estimated cancellation risk.
- For order 105029, the INR 1491 basket raised the estimated cancellation risk, while the promotion offset part of that effect.
- For order 108288, the INR 148 basket and the 2.31 km trip both lowered the estimated cancellation risk.
