# Part A — Order data and statistical audit

## 1. Cleaning and split

The file contained 12,400 rows. Removing 400 exact copies
and 40 orders with zero items or negative distance left **11,960 orders**.

The missing count rises in step 2 because the raw file uses the text `NA` for
240 missing weather readings. Reading that field as text first makes the change visible.
The table counts missing cells across distance, preparation time, rider load and weather.

| Stage | Rows | Missing cells | Distance | Prep | Load | Weather | Flagged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Raw | 12400 | 1245 | 493 | 376 | 376 | 0 | — |
| 1. Exact duplicates removed | 12000 | 1200 | 480 | 360 | 360 | 0 | — |
| 2. Strings standardised | 12000 | 1440 | 480 | 360 | 360 | 240 | — |
| 3. Types corrected | 12000 | 1440 | 480 | 360 | 360 | 240 | — |
| 4. Impossible orders removed | 11960 | 1437 | 479 | 360 | 359 | 239 | — |
| train.csv | 9568 | 1148 | 388 | 286 | 281 | 193 | 124 |
| test.csv | 2392 | 289 | 91 | 74 | 78 | 46 | 30 |
| train_imputed.csv | 9568 | 0 | 0 | 0 | 0 | 0 | 124 |
| test_imputed.csv | 2392 | 0 | 0 | 0 | 0 | 0 | 30 |

All five raw and cleaning counts agree with the reference run.

For dates such as `02/03/2026`, the first number is the day. The parser handles
`%d/%m/%Y %H:%M` separately from `%Y-%m-%d %H:%M` to avoid swapping the day and month.
All timestamps fell between 2026-01-01 00:00 and 2026-04-30 23:59 inclusive.

The 80/20 split used seed 42 and stratification on `cancelled`. It came before the outlier,
imputation and exploratory calculations.

### Training fences for order value in INR

| Q1 | Q3 | IQR | Lower | Upper |
| --- | --- | --- | --- | --- |
| 404 | 1066 | 662 | -589 | 2059 |

The rule flags values below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR.
A flagged order keeps its original item count and rupee value so that Part C can evaluate unusual baskets.

### Values fitted on training orders only

| distance_km | prep_time_min | rider_load | weather |
| --- | --- | --- | --- |
| 3.56 | 18.2 | 2 | clear |

The audit fills numeric gaps with training medians and weather gaps with the training mode.
This places 193 training orders with unknown weather in the `clear` group.
The original split files retain those gaps. All subsequent estimates and tests use training orders.

## 2. Data quality

The raw inventory counts distinct orders after exact deduplication. An order with two defects in a dimension
counts once in its total. “In train” counts the affected IDs that survived cleaning and entered training.
The future-date check uses a fixed audit time of 2026-12-19 23:59 IST.

| Dimension | Raw defects (rows) | Distinct rows | In train | Treatment |
| --- | --- | --- | --- | --- |
| Accuracy | Zero items (25), negative distance (15) | 40 | 0 | Step 4 removes invalid orders |
| Completeness | Blank fields (1165), literal NA (240) | 1382 | 1101 | Step 2 recognises NA, then training fills after the split |
| Consistency | Day first (2400), city changes (1438), INR text (1200) | 4408 | 3550 | Step 2 standardises city. Step 3 converts times and amounts |
| Timeliness | Outside window (0), future (0) | 0 | 0 | Step 3 parses dates. The final assertion checks the range |

## 3. Restaurant and customer joins

Each order must match one restaurant and one customer. Both left joins keep the order's city.
Removing the customer city before the second join avoids duplicate city columns.

| Indicator | Matched | Unmatched | Rows |
| --- | --- | --- | --- |
| _merge_restaurant | 9568 | 0 | 9568 |
| _merge_customer | 9568 | 0 | 9568 |

## 4. Delivery performance on imputed training orders

### City and weather

The cancellation rate is the fraction of orders with `cancelled = 1`.

| city | weather | mean_minutes | orders | cancellation_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.683033 | 1332 | 0.059309 |
| Bengaluru | rain | 57.987857 | 420 | 0.052381 |
| Bengaluru | heavy_rain | 65.616429 | 140 | 0.164286 |
| Mumbai | clear | 51.495473 | 1502 | 0.073236 |
| Mumbai | rain | 58.149884 | 431 | 0.074246 |
| Mumbai | heavy_rain | 64.61129 | 186 | 0.134409 |
| Delhi | clear | 51.38773 | 1304 | 0.052147 |
| Delhi | rain | 57.213203 | 409 | 0.046455 |
| Delhi | heavy_rain | 64.714094 | 149 | 0.134228 |
| Hyderabad | clear | 51.418014 | 1249 | 0.056845 |
| Hyderabad | rain | 56.650411 | 365 | 0.063014 |
| Hyderabad | heavy_rain | 65.838655 | 119 | 0.117647 |
| Pune | clear | 51.621429 | 1372 | 0.05102 |
| Pune | rain | 57.215187 | 428 | 0.056075 |
| Pune | heavy_rain | 67.693827 | 162 | 0.160494 |

### Deliveries strictly over 60 minutes

The two percentage columns use the same city denominators.

| city | orders | late_orders | mean_minutes | above_60_pct | numpy_pct |
| --- | --- | --- | --- | --- | --- |
| Bengaluru | 1892 | 573 | 54.113636 | 30.285412 | 30.285412 |
| Mumbai | 2119 | 638 | 54.000236 | 30.108542 | 30.108542 |
| Delhi | 1862 | 572 | 53.733727 | 30.719656 | 30.719656 |
| Hyderabad | 1733 | 506 | 53.510271 | 29.197923 | 29.197923 |
| Pune | 1962 | 589 | 54.168756 | 30.020387 | 30.020387 |

### NumPy mean minutes by city and weather

| city | clear | rain | heavy_rain |
| --- | --- | --- | --- |
| Bengaluru | 51.683033 | 57.987857 | 65.616429 |
| Mumbai | 51.495473 | 58.149884 | 64.61129 |
| Delhi | 51.38773 | 57.213203 | 64.714094 |
| Hyderabad | 51.418014 | 56.650411 | 65.838655 |
| Pune | 51.621429 | 57.215187 | 67.693827 |

| NumPy comparison with pandas | Maximum absolute difference | Required bound |
| --- | --- | --- |
| Over 60 minutes, percentage points | 3.5527136788e-15 | < 1e-6 |
| Mean matrix, minutes | 1.42108547152e-14 | < 1e-6 |

Both comparisons passed using unrounded values.

## 5. Skewness and delivery-time correlations

The log transformation uses the natural logarithm of positive observations. Raw exports are unchanged.

| Feature | Original skew | Natural log skew |
| --- | --- | --- |
| delivery_time_min | 0.71726 | -0.089204 |
| order_value_inr | 10.577801 | 0.667194 |

The ranking uses absolute Pearson correlation and displays the sign. Candidate numeric order inputs
were `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load` and `promo_used`.
Identifiers, outcomes and derived flags were excluded.

| Feature | Pearson r |
| --- | --- |
| distance_km | 0.782005 |
| prep_time_min | 0.370282 |
| rider_load | 0.19145 |

## 6. Statistical tests

The analysis uses the imputed training split. Each Shapiro–Wilk test used a random sample
without replacement with seed 42. The weather comparison uses all clear and rain observations.
The five-city comparison includes all weather categories. The city means appear in section 4.

| weather | size | mean | median | Shapiro sample |
| --- | --- | --- | --- | --- |
| clear | 6759 | 51.522903 | 49.7 | 500 |
| rain | 2053 | 57.46868 | 55.5 | 500 |

Mean delivery time differed by **5.945777 minutes** (rain minus clear).

Shapiro–Wilk rejected normality for both weather samples. Mann–Whitney and Kruskal–Wallis compare ranks. The difference in sample means is descriptive.

### Hypotheses

| Test | H0 | H1 |
| --- | --- | --- |
| Shapiro–Wilk (clear) | Delivery times are normal | Delivery times depart from normality |
| Shapiro–Wilk (rain) | Delivery times are normal | Delivery times depart from normality |
| Mann–Whitney | Clear and rain delivery distributions match | Their distributions differ |
| Kruskal–Wallis | All five city distributions match | At least one city distribution differs |
| Chi-square (df=3) | Payment mode and cancellation are independent | They are associated |

### Results

Each decision uses the unrounded p-value and rejects H0 when p < 0.05.
The weather comparison is two-sided.

| Test | Symbol | Statistic | p-value | Alpha | Decision |
| --- | --- | --- | --- | --- | --- |
| Shapiro–Wilk (clear) | W | 0.965823493 | 2.17466749e-09 | 0.05 | Reject H0 |
| Shapiro–Wilk (rain) | W | 0.982343812 | 9.23173874e-06 | 0.05 | Reject H0 |
| Mann–Whitney | U | 5216525 | 3.26991704e-65 | 0.05 | Reject H0 |
| Kruskal–Wallis | H | 2.99359158 | 0.558898407 | 0.05 | Fail to reject H0 |
| Chi-square (df=3) | χ² | 182.224912 | 2.91723252e-39 | 0.05 | Reject H0 |

### Payment mode and cancellation

Columns 0 and 1 denote completed and cancelled orders respectively.

**Observed counts**

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

**Expected counts under independence**

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1810.269022 | 126.730978 |
| cod | 1701.858487 | 119.141513 |
| upi | 4577.541388 | 320.458612 |
| wallet | 852.331104 | 59.668896 |

## 7. Mean delivery time and uncertainty

The 95% interval uses the training sample mean ± 1.96 × s / √n, with the sample standard deviation
computed using n − 1 in the denominator. All quantities except n are in minutes.

| n | Mean | Sample SD | SE | Margin | Lower 95% | Upper 95% |
| --- | --- | --- | --- | --- | --- | --- |
| 9568 | 53.916607 | 14.557477 | 0.148825 | 0.291697 | 53.624911 | 54.208304 |

<!-- Personal analysis -->

## 8. Interpretation (draft)

### What should change the delivery estimate?

Across the six numeric inputs, distance had the strongest correlation with delivery time
(r = 0.782). The weather results also point to a practical difference. Average delivery
time was 57.47 minutes in rain and 51.52 minutes in clear weather. The medians tell
a similar story at 55.5 and 49.7 minutes.

Both the clear and rain samples failed the Shapiro–Wilk normality check. The
Mann–Whitney result gives evidence that the delivery-time distributions differ.
One detail matters before using the gap to change an ETA. The clear group includes
193 orders with missing weather. A useful next check would repeat the comparison
using only orders with recorded weather.

A Type I error here would mean changing the estimate for rain because of a difference
that does not exist. A Type II error would mean overlooking a real weather difference.

The city comparison was less convincing. The share of deliveries over an hour ranged
from 29.20% in Hyderabad to 30.72% in Delhi. The Kruskal–Wallis test on delivery times
(p = 0.559) gives little support for separate delivery estimates based on city alone.

### Which orders deserve a closer look?

The log transform brought basket-value skewness down from 10.578 to 0.667.
Keeping the original amounts means we can still check whether a detector picks up
unusually large baskets later.

Cash on delivery and UPI had almost the same number of cancellations, 247 and 245.
The comparison changes once we look at how often each payment method was used.
Under independence, the expected counts were about 119 for cash on delivery and
320 for UPI. The chi-square test supports an association between payment and
cancellation. Differences in distance or basket value could also contribute, so
this table alone cannot tell us whether changing a customer's payment method
would affect the chance of cancellation.

### How precise is the average?

The estimated mean was 53.92 minutes, with a 95% confidence interval from 53.62 to
54.21 minutes. In repeated comparable samples, about 95% of intervals built this
way would contain the population mean. A single order can easily take longer.
The interval assumes independent orders, an assumption that may be weaker when
the same customers and restaurants appear repeatedly.
