"""Render ETA evidence from the fitted models and the saved FINAL row."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import BANDS
from src.reporting import markdown_table

REPORT = Path("reports/partB_eta_model.md")
NOTES = "<!-- Personal analysis -->"


def search_tables(search):
    candidates = search.runs.drop(index="XGB_STOP")
    best = candidates.loc[list(search.family_best.values())].reset_index()
    summary = best[["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]]
    params = candidates["params_json"].map(json.loads)
    neighbours = candidates.loc[candidates.model.eq("kNN"), ["cv_rmse_mean", "cv_rmse_std"]].copy()
    neighbours.insert(0, "k", [params[i]["n_neighbors"] for i in neighbours.index])
    penalties = []
    for name in ["Ridge", "Lasso", "ElasticNet"]:
        for run_id, row in candidates[candidates.model.eq(name)].iterrows():
            penalties.append([name, f"{params[run_id]['alpha']:.8g}", row.cv_rmse_mean,
                              row.cv_rmse_std, "yes" if search.family_best[name] == run_id else ""])
    grid = pd.DataFrame(penalties, columns=["Model", "Alpha", "CV RMSE", "Fold SD", "Selected"])
    return summary, neighbours, grid


def render_results(search, linear, evaluation, final):
    summary, neighbours, grid = search_tables(search)
    best_k = neighbours.loc[neighbours.cv_rmse_mean.idxmin(), "k"]
    ranked = summary.sort_values("cv_rmse_mean", kind="stable")
    first, runner_up = ranked.iloc[0], ranked.iloc[1]
    gap = runner_up.cv_rmse_mean - first.cv_rmse_mean
    baseline = evaluation["baseline"]
    reduction = 100 * (1 - final.test_rmse / baseline)
    status = "met" if final.test_rmse <= 0.7 * baseline else "missed"
    references = pd.DataFrame([linear["references"]])
    zeros = ", ".join(f"`{s}`" for s in linear["zeros"]) or "None"
    forest, stop = search.forest, search.stopping
    xgb_runs = search.runs[search.runs.notes.str.startswith("RandomizedSearchCV")]
    xgb_best = search.runs.loc[search.family_best["XGBoost"]]
    size = evaluation["size"]
    train_size = search.fit_size + search.val_size
    predictions = ", ".join(f"{p:.6f}" for p in evaluation["first_five"])
    return f"""# Part B1 — Delivery time at checkout

## 1. Decision and target

The checkout page needs an estimate of `delivery_time_min` for each order. This is a regression
problem. RMSE measures the error in minutes and gives extra weight to large misses.
The baseline quotes the same training mean of {evaluation['training_mean']:.6f} minutes to every customer.
The target is a reduction in test RMSE of at least 30% relative to that baseline.

| Test orders | Baseline RMSE | Maximum RMSE for target | Final model | RMSE | MAE | R² | Reduction | Target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| {evaluation['test_size']} | {baseline:.6f} | {0.7 * baseline:.6f} | {final.model} | {final.test_rmse:.6f} | {final.test_mae:.6f} | {final.test_r2:.6f} | {reduction:.4f}% | {status} |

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

{markdown_table(references)}

The rank check includes a column of ones on the full training design.

{markdown_table(linear['ranks'])}

### Three largest absolute linear coefficients

{markdown_table(linear['coefficients'])}

A positive coefficient adds minutes and a negative one subtracts them when all other design columns are fixed.
For distance this holds its band fixed. A category effect is relative to the named
reference level. These are conditional associations.

### Choosing k

{markdown_table(neighbours)}

The lowest mean five-fold RMSE occurred at **k = {best_k}**.

## 4. Penalty strength

The grids use logarithmic spacing. ElasticNet uses an L1 proportion of 0.5.
Each selected row minimises the mean held-out fold RMSE within that family.

{markdown_table(grid)}

Lasso set **{len(linear['zeros'])}** coefficients exactly to zero on the full training split.

{zeros}

The L1 penalty has a corner at zero, which allows a small coefficient to become exactly
zero. Ridge's smooth squared penalty generally shrinks it continuously. A zero dummy
leaves the same fitted contribution as its reference category, other columns held fixed.

## 5. Tree models on the shared validation split

The random forest used 100 trees, a maximum depth of 12 and a minimum of 8 observations per leaf.

| Out-of-bag R² | Validation R² | OOB minus validation |
| --- | --- | --- |
| {forest['oob']:.6f} | {forest['validation']:.6f} | {forest['oob']-forest['validation']:+.6f} |

OOB estimates use trees that left each fitting row out of the bootstrap sample.
Validation R² uses the same untouched validation orders for every tree.

### Forest importance

{markdown_table(forest['ranking'])}

Impurity importance rewards training splits and can favour features with many cut points.
Permutation importance measures the mean validation RMSE increase across five shuffles of
one encoded column. Correlated columns can compensate for a shuffled feature.

### XGBoost

A separate depth-3 fit with learning rate 0.06 monitored the shared validation RMSE for
up to 1,200 rounds with patience 30. The validation inputs used the same transformer fitted
on the inner training rows.

| Best iteration (zero-based) | Trees used | Rounds trained | Validation RMSE |
| --- | --- | --- | --- |
| {stop['best_iteration']} | {stop['rounds']} | {stop['trained']} | {stop['rmse']:.6f} |

Only this fit used early stopping. The diagnostic `XGB_STOP` row uses its effective tree
count for a separate fixed-length CV check. Its count has already seen the validation
rows, so it was excluded from model selection.

## 6. Model selection and tracking

The same five shuffled folds (seed 42) covered {train_size:,} training orders for each candidate.
Every `val_rmse` uses a separate fit on the same {search.fit_size:,} orders and evaluates the
same {search.val_size:,} orders from a single 80/20 training split, also seeded at 42.
The validation set overlaps the CV pool. Only the final test scores measure performance on orders outside that pool.

Exhaustive searches covered k and the three penalty grids. RandomizedSearchCV sampled
{len(xgb_runs)} XGBoost configurations with seed 42. The best sampled configuration was
`{xgb_best.params_json}`.

| Selection rule | Winning run | Model | Configurations ranked | Total log rows |
| --- | --- | --- | --- | --- |
| Smallest mean fold RMSE, first in grid order on an exact tie | {search.winner} | {final.model} | {len(search.runs)-1} | {len(search.runs)+1} |

{markdown_table(summary)}

The best {first.model} configuration led {runner_up.model} by {gap:.6f} minutes in mean CV RMSE.
The winning model's fold SD was {first.cv_rmse_std:.6f} minutes. The ranking follows the
predefined rule even when the gap is small compared with the fold variation.

Each row above represents the best configuration in its family. The log records every
candidate with its mean and population SD across five folds, the stopped diagnostic and
one final refit. The final row retains the winning validation score from before refitting.
Only that row contains test metrics.

Selected parameters are `{final.params_json}`.

SHA-256 of `data/train.csv` is `{final.data_version}`.

## 7. Where estimates miss

A positive residual means the delivery took longer than quoted. Residuals equal actual
minus predicted minutes. The mean was **{evaluation['residual_mean']:.6f}** minutes and
the sample standard deviation was **{evaluation['residual_sd']:.6f}** minutes.

### City

{markdown_table(evaluation['cities'])}

### Distance before imputation

Short is under 3 km, medium is 3 to under 7 km, and long is 7 km or more.
Rows without a recorded distance appear only in the separate distance-missing group.

{markdown_table(evaluation['bands'])}

## 8. Saved model

`models/eta_pipeline.joblib` occupies {size:,} bytes ({size / 1e6:.6f} MB).
Its SHA-256 is `{evaluation['hash']}`.

The first five predictions after reloading were `{predictions}` minutes in test-file order. It reads the same `data/restaurants.csv` at prediction time.
Never load a model file from an untrusted source. Pickled objects can execute code."""


def draft_interpretation(evaluation, final):
    bands = evaluation["bands"].set_index("Segment")
    spread = bands.loc[BANDS[:3], "residual_sd"].to_numpy()
    if np.all(np.diff(spread) > 0):
        pattern = "Residual spread increased across all three recorded distance bands."
        action = "Wider delivery windows on longer trips would better reflect that uncertainty."
    elif spread[-1] > spread[0]:
        pattern = "Long trips had more variable errors than short trips, with an uneven pattern in between."
        action = "Use each band's observed errors to set the width of its quoted window."
    else:
        pattern = "The recorded bands showed no consistent increase in spread with distance."
        action = "Check each band's errors before widening a quote solely because of distance."
    segments = pd.concat([evaluation["cities"], evaluation["bands"]], ignore_index=True)
    worst = segments.loc[segments.rmse.idxmax()]
    return f"""## 9. Interpretation (draft)

The absolute error averaged {final.test_mae:.2f} minutes per order. {pattern}
{action}

The least reliable reported segment was **{worst.Segment}**, with RMSE of {worst.rmse:.2f} minutes.
At checkout the restaurant average can miss an unusually slow kitchen shift, and the
model cannot yet see the assigned rider's workload."""


def write_eta_report(search, linear, evaluation, final, path=REPORT):
    """Keep edits to the discussion separate from the computed evidence."""
    measured = render_results(search, linear, evaluation, final)
    discussion = "\n\n" + draft_interpretation(evaluation, final) + "\n"
    if path.exists():
        previous = path.read_text(encoding="utf-8")
        if previous.count(NOTES) == 1:
            old_results, discussion = previous.split(NOTES)
            if old_results.strip() != measured.strip():
                warnings.warn("Results changed. Review the preserved ETA discussion.", stacklevel=2)
        elif "<!-- ETA skeleton -->" not in previous:
            raise ValueError(f"Expected one {NOTES} marker. Existing report kept.")
    path.parent.mkdir(exist_ok=True)
    text = f"{measured}\n\n{NOTES}{discussion}"
    path.write_text(text, encoding="utf-8")
    print(text)
