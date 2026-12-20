# Part B1 — Delivery time at checkout

## 1. Decision and target

The checkout page needs an estimate of `delivery_time_min` for each order. This is a regression
problem. RMSE measures the error in minutes and gives extra weight to large misses.
The baseline quotes the same training mean of 53.916607 minutes to every customer.
The target is a reduction in test RMSE of at least 30% relative to that baseline.

| Test orders | Baseline RMSE | Maximum RMSE for target | Final model | RMSE | MAE | R² | Reduction | Target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2392 | 14.749624 | 10.324737 | Lasso | 6.106331 | 4.658815 | 0.828591 | 58.6001% | met |

The final metrics above come from the `FINAL` row of `experiments/experiment_log.csv`.
The baseline and the selected model were scored after all choices were frozen.

## 2. Which fields exist at checkout?

The estimate assumes a customer has selected a restaurant, basket, address and payment method.
Actual kitchen work and rider assignment happen later.

| Field | Treatment | Reason |
| --- | --- | --- |
| `order_id` | Exclude | A tracking key has no delivery-time meaning. |
| `customer_id` | Exclude | A raw account key can encourage memorisation of repeat customers. |
| `delivery_time_min` | Target only | The completed duration is the quantity being predicted. |
| `cancelled` | Exclude | The final outcome is unknown at checkout. |
| `refund_issued` | Exclude | Refunds are recorded after the outcome. |
| `prep_time_min` | Exclude | The kitchen has yet to prepare this order. The catalogue supplies `avg_prep_min`. |
| `rider_load` | Exclude | The assigned rider's workload is unknown at this point. |
| `restaurant_id` | Lookup only | Join the restaurant catalogue and map the key to a training frequency. |
| `order_ts` | Extract time fields | Use hour, 19–21 inclusive peak flag, and 24-hour sine and cosine. |
| `is_value_outlier` | Exclude | Part A fitted this extra flag before the inner CV folds were drawn. |

The remaining order inputs are `city`, `items`, `order_value_inr`, `distance_km`, `weather`,
`payment_mode` and `promo_used`. The catalogue adds rating, average preparation time,
price tier and cuisine. The interaction `promo_items` is the item count times `promo_used`.
Distance bands use the fixed boundaries in section 7. An absent distance keeps its own band.

The first pipeline step calls `build_features` through a `FunctionTransformer`. Its `kw_args`
hold restaurant counts computed once on all Part A training orders. This target-free count
uses no test orders. An unseen ID gets zero. Within each fold the column transformer learns
numeric medians, standardisation, categorical modes and one-hot categories. Unknown categories
are ignored. The input is `train.csv` with its original missing values.

## 3. Linear regression and nearest neighbours

A full set of indicators adds up to the intercept. Dropping the first level in each
categorical field makes the following reference levels explicit.

| city | weather | payment_mode | cuisine | distance_band |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | card | Biryani | distance missing |

The rank check includes a column of ones on the full training design.

| Model | Rank | Columns with intercept |
| --- | --- | --- |
| LinearRegression | 31 | 31 |
| Ridge | 31 | 31 |
| Lasso | 31 | 31 |
| ElasticNet | 31 | 31 |

### Three largest absolute linear coefficients

| Feature | Change with other columns fixed | Minutes |
| --- | --- | --- |
| weather_heavy_rain | weather = heavy_rain compared with clear | +14.044877 |
| distance_km | Increase distance_km by one training SD (2.7114 original units) | +11.256093 |
| weather_rain | weather = rain compared with clear | +5.947216 |

A positive coefficient adds minutes and a negative one subtracts them when all other design columns are fixed.
For distance this holds its band fixed. A category effect is relative to the named
reference level. These are conditional associations.

### Choosing k

| k | cv_rmse_mean | cv_rmse_std |
| --- | --- | --- |
| 3 | 8.77682 | 0.126602 |
| 5 | 8.343674 | 0.126055 |
| 7 | 8.165534 | 0.166749 |
| 9 | 8.078085 | 0.166289 |
| 11 | 8.013189 | 0.173861 |
| 13 | 7.988825 | 0.165098 |
| 15 | 8.003981 | 0.16932 |
| 17 | 8.012981 | 0.184067 |
| 19 | 8.021561 | 0.197357 |
| 21 | 8.035298 | 0.211689 |
| 23 | 8.04735 | 0.211592 |
| 25 | 8.065973 | 0.210992 |
| 27 | 8.071583 | 0.213367 |
| 29 | 8.079318 | 0.203862 |
| 31 | 8.095327 | 0.204447 |

The lowest mean five-fold RMSE occurred at **k = 13**.

## 4. Penalty strength

The grids use logarithmic spacing. ElasticNet uses an L1 proportion of 0.5.
Each selected row minimises the mean held-out fold RMSE within that family.

| Model | Alpha | CV RMSE | Fold SD | Selected |
| --- | --- | --- | --- | --- |
| Ridge | 0.001 | 5.986914 | 0.152133 |  |
| Ridge | 0.0056234133 | 5.986914 | 0.152132 |  |
| Ridge | 0.031622777 | 5.986913 | 0.15213 |  |
| Ridge | 0.17782794 | 5.986904 | 0.152119 |  |
| Ridge | 1 | 5.986861 | 0.152057 |  |
| Ridge | 5.6234133 | 5.9868 | 0.151708 | yes |
| Ridge | 31.622777 | 5.991031 | 0.149804 |  |
| Ridge | 177.82794 | 6.081346 | 0.142953 |  |
| Ridge | 1000 | 6.698091 | 0.140685 |  |
| Lasso | 0.0001 | 5.986839 | 0.152125 |  |
| Lasso | 0.00031622777 | 5.98668 | 0.152109 |  |
| Lasso | 0.001 | 5.986308 | 0.152134 |  |
| Lasso | 0.0031622777 | 5.985398 | 0.152308 |  |
| Lasso | 0.01 | 5.985222 | 0.152297 | yes |
| Lasso | 0.031622777 | 5.989751 | 0.153055 |  |
| Lasso | 0.1 | 6.011071 | 0.147622 |  |
| Lasso | 0.31622777 | 6.203466 | 0.140994 |  |
| Lasso | 1 | 7.503643 | 0.137587 |  |
| ElasticNet | 0.0001 | 5.986855 | 0.1521 |  |
| ElasticNet | 0.00031622777 | 5.986738 | 0.152029 |  |
| ElasticNet | 0.001 | 5.986504 | 0.151836 | yes |
| ElasticNet | 0.0031622777 | 5.986691 | 0.151263 |  |
| ElasticNet | 0.01 | 5.992324 | 0.148938 |  |
| ElasticNet | 0.031622777 | 6.043568 | 0.144104 |  |
| ElasticNet | 0.1 | 6.294631 | 0.139466 |  |
| ElasticNet | 0.31622777 | 6.974273 | 0.144876 |  |
| ElasticNet | 1 | 8.460895 | 0.172879 |  |

Lasso set **7** coefficients exactly to zero on the full training split.

`items`, `hour_sin`, `hour_cos`, `city_Mumbai`, `city_Pune`, `payment_mode_cod`, `payment_mode_wallet`

The L1 penalty has a corner at zero, which allows a small coefficient to become exactly
zero. Ridge's smooth squared penalty generally shrinks it continuously. A zero dummy
leaves the same fitted contribution as its reference category, other columns held fixed.

## 5. Tree models on the shared validation split

The random forest used 100 trees, a maximum depth of 12 and a minimum of 8 observations per leaf.

| Out-of-bag R² | Validation R² | OOB minus validation |
| --- | --- | --- |
| 0.815093 | 0.809682 | +0.005411 |

OOB estimates use trees that left each fitting row out of the bootstrap sample.
Validation R² uses the same untouched validation orders for every tree.

### Forest importance

| Impurity feature | Impurity share | Permutation feature | RMSE increase (min) |
| --- | --- | --- | --- |
| distance_km | 0.712166 | distance_km | 10.269666 |
| avg_prep_min | 0.133388 | avg_prep_min | 2.808961 |
| weather_clear | 0.058172 | weather_clear | 1.814277 |
| peak_hour | 0.026655 | peak_hour | 0.747968 |
| weather_heavy_rain | 0.019396 | weather_heavy_rain | 0.255589 |

Impurity importance rewards training splits and can favour features with many cut points.
Permutation importance measures the mean validation RMSE increase across five shuffles of
one encoded column. Correlated columns can compensate for a shuffled feature.

### XGBoost

A separate depth-3 fit with learning rate 0.06 monitored the shared validation RMSE for
up to 1,200 rounds with patience 30. The validation inputs used the same transformer fitted
on the inner training rows.

| Best iteration (zero-based) | Trees used | Rounds trained | Validation RMSE |
| --- | --- | --- | --- |
| 149 | 150 | 180 | 6.054719 |

Only this fit used early stopping. The diagnostic `XGB_STOP` row uses its effective tree
count for a separate fixed-length CV check. Its count has already seen the validation
rows, so it was excluded from model selection.

## 6. Model selection and tracking

The same five shuffled folds (seed 42) covered 9,568 training orders for each candidate.
Every `val_rmse` uses a separate fit on the same 7,654 orders and evaluates the
same 1,914 orders from a single 80/20 training split, also seeded at 42.
The validation set overlaps the CV pool. Only the final test scores measure performance on orders outside that pool.

Exhaustive searches covered k and the three penalty grids. RandomizedSearchCV sampled
20 XGBoost configurations with seed 42. The best sampled configuration was
`{"colsample_bytree": 0.8, "eval_metric": "rmse", "learning_rate": 0.12, "max_depth": 2, "min_child_weight": 5, "n_estimators": 140, "n_jobs": 1, "objective": "reg:squarederror", "random_state": 42, "subsample": 1.0, "tree_method": "hist"}`.

| Selection rule | Winning run | Model | Configurations ranked | Total log rows |
| --- | --- | --- | --- | --- |
| Smallest mean fold RMSE, first in grid order on an exact tie | ETA030 | Lasso | 64 | 66 |

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse |
| --- | --- | --- | --- | --- |
| ETA001 | LinearRegression | 5.986914 | 0.152133 | 6.016164 |
| ETA007 | kNN | 7.988825 | 0.165098 | 7.964962 |
| ETA022 | Ridge | 5.9868 | 0.151708 | 6.016541 |
| ETA030 | Lasso | 5.985222 | 0.152297 | 6.017753 |
| ETA037 | ElasticNet | 5.986504 | 0.151836 | 6.016294 |
| ETA044 | RandomForest | 6.255665 | 0.125244 | 6.241913 |
| ETA055 | XGBoost | 6.064682 | 0.157093 | 6.110277 |

The best Lasso configuration led ElasticNet by 0.001282 minutes in mean CV RMSE.
The winning model's fold SD was 0.152297 minutes. The ranking follows the
predefined rule even when the gap is small compared with the fold variation.

Each row above represents the best configuration in its family. The log records every
candidate with its mean and population SD across five folds, the stopped diagnostic and
one final refit. The final row retains the winning validation score from before refitting.
Only that row contains test metrics.

Selected parameters are `{"alpha": 0.01, "max_iter": 10000, "random_state": 42}`.

SHA-256 of `data/train.csv` is `243f86b5baad4ccab41afab96bfb682413cedcd3d7280077672829f4a610c0c6`.

## 7. Where estimates miss

A positive residual means the delivery took longer than quoted. Residuals equal actual
minus predicted minutes. The mean was **0.011048** minutes and
the sample standard deviation was **6.107598** minutes.

### City

| Segment | orders | rmse | residual_mean | residual_sd |
| --- | --- | --- | --- | --- |
| Bengaluru | 518 | 5.8864 | 0.076798 | 5.891589 |
| Mumbai | 525 | 6.102598 | 0.075146 | 6.107955 |
| Delhi | 450 | 5.924624 | 0.214589 | 5.927326 |
| Hyderabad | 426 | 5.88916 | 0.130274 | 5.894641 |
| Pune | 473 | 6.682244 | -0.433123 | 6.675252 |

### Distance before imputation

Short is under 3 km, medium is 3 to under 7 km, and long is 7 km or more.
Rows without a recorded distance appear only in the separate distance-missing group.

| Segment | orders | rmse | residual_mean | residual_sd |
| --- | --- | --- | --- | --- |
| short | 943 | 5.070885 | 0.135257 | 5.071771 |
| medium | 1027 | 5.497884 | -0.193818 | 5.497144 |
| long | 331 | 6.833527 | 0.193576 | 6.841126 |
| distance missing | 91 | 14.236384 | 0.372054 | 14.310367 |

## 8. Saved model

`models/eta_pipeline.joblib` occupies 3,342 bytes (0.003342 MB).
Its SHA-256 is `d60339e4bc878aa4337a645416da87901912fd9701e962a7ab9ca80d40211514`.

The first five predictions after reloading were `51.822635, 49.947370, 59.144524, 40.870387, 49.165812` minutes in test-file order. It reads the same `data/restaurants.csv` at prediction time.
Never load a model file from an untrusted source. Pickled objects can execute code.

<!-- Personal analysis -->

## 9. Interpretation (draft)

The absolute error averaged 4.66 minutes per order. Residual spread increased across all three recorded distance bands.
Wider delivery windows on longer trips would better reflect that uncertainty.

The least reliable reported segment was **distance missing**, with RMSE of 14.24 minutes.
At checkout the restaurant average can miss an unusually slow kitchen shift, and the
model cannot yet see the assigned rider's workload.
