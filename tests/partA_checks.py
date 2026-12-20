"""Independent checks of the saved files, train-only transformations and report."""

import math
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.model_selection import train_test_split

from src.cleaning import (
    DATA, GAP_COLUMNS, NUMERIC_GAPS, SEED, assert_clean_orders, clean_orders,
    flag_outliers, impute_train_test, parse_timestamps, read_orders, snapshot,
)
from src.part_a_report import NOTES, REPORT, build_report, reference_check, write_report
from src.statistics_audit import confidence_interval, group_tables, join_dimensions


def check_order_contract(raw, cleaned):
    assert raw.duplicated().sum() == 400, "Check that the generator is unchanged"
    distinct = raw.drop_duplicates()
    assert distinct["items"].eq(0).sum() == 25
    assert distinct["distance_km"].lt(0).sum() == 15
    assert distinct["weather"].eq("NA").sum() == 240
    steps = pd.DataFrame(cleaned.attrs["cleaning_log"])
    assert steps.loc[2, "Missing cells"] - steps.loc[1, "Missing cells"] == 240
    print(reference_check(steps))
    assert_clean_orders(cleaned)
    example = pd.Series(["2026-02-03 12:34", "02/03/2026 12:34"])
    assert parse_timestamps(example).dt.strftime("%Y-%m-%d").tolist() == ["2026-02-03", "2026-03-02"]
    # Verify every surviving basket against an independent parsing of the source.
    source = distinct.set_index("order_id").loc[cleaned["order_id"]]
    rupees = source["order_value_inr"].str.replace(r"INR |,", "", regex=True).astype(float)
    np.testing.assert_array_equal(cleaned["order_value_inr"], rupees)
    np.testing.assert_array_equal(cleaned["items"], source["items"])
    print("PASS | Raw defects, timestamp ambiguity and uncapped basket values")


def check_no_leakage():
    # Tiny artificial splits make a pooled statistic visibly different.
    train = pd.DataFrame({
        "order_value_inr": [10, 20, 30, 40, 50],
        "distance_km": [1, 2, 3, 4, np.nan],
        "prep_time_min": [10, 20, 30, 40, np.nan],
        "rider_load": [0, 1, 2, 3, np.nan],
        "weather": ["clear", "clear", "clear", "rain", None],
    })
    test = train.copy()
    test.loc[:3, NUMERIC_GAPS] = 1000
    test.loc[:3, "weather"] = "heavy_rain"
    test["order_value_inr"] = [70, 71, 800, 900, 1000]
    original = test.copy()
    a, b = flag_outliers(train, test)
    # Q1=20, Q3=40. A value on the upper fence (70) is still inside.
    assert a["is_value_outlier"].sum() == 0
    assert b["is_value_outlier"].tolist() == [0, 1, 1, 1, 1]
    for frame in impute_train_test(train, test):
        assert frame.loc[4, GAP_COLUMNS].tolist() == [2.5, 25, 1.5, "clear"]
    assert_frame_equal(test, original)
    print("PASS | Shifted test inputs did not alter fences or fills")


def check_exports(cleaned):
    train, test = train_test_split(cleaned, test_size=0.2, stratify=cleaned["cancelled"],
                                   random_state=SEED)
    q1, q3 = np.percentile(train["order_value_inr"], [25, 75])
    lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    fills = {col: np.nanmedian(train[col]) for col in NUMERIC_GAPS}
    fills["weather"] = train["weather"].value_counts().idxmax()
    for name, split in [("train", train), ("test", test)]:
        actual = pd.read_csv(DATA / f"{name}.csv", parse_dates=["order_ts"])
        full = pd.read_csv(DATA / f"{name}_imputed.csv", parse_dates=["order_ts"])
        expected = split.reset_index(drop=True)
        values = expected["order_value_inr"]
        expected["is_value_outlier"] = ((values < lower) | (values > upper)).astype(int)
        # CSV blanks load as NaN. Align the null representation and still compare every cell.
        for frame in (actual, expected, full):
            frame["weather"] = frame["weather"].astype("string")
        assert_frame_equal(actual, expected, check_dtype=False, check_exact=True)
        assert_frame_equal(full, expected.fillna(fills), check_dtype=False, check_exact=True)
        assert actual[GAP_COLUMNS].isna().any().all()
        assert not full.isna().any().any()
        print(f"PASS | {name} membership, source values, flags and imputation")
    return pd.read_csv(DATA / "train_imputed.csv")


def check_report(raw, clean, train):
    merged, checks = join_dimensions(train)
    assert checks["Unmatched"].sum() == 0
    pairs, cities, matrix, pct_err, mean_err = group_tables(merged)
    assert (len(pairs), len(cities), len(matrix)) == (15, 5, 5)
    print(f"PASS | Unmatched=0 | max percentage error={pct_err:.12g} | max mean error={mean_err:.12g}")
    ci = confidence_interval(train).iloc[0]
    half_width = 1.96 * np.std(train["delivery_time_min"], ddof=1) / math.sqrt(len(train))
    assert abs(ci["Upper 95%"] - ci["Lower 95%"] - 2 * half_width) < 1e-10

    # Reconstruct the audit from saved data to reject stale or incomplete numerical tables.
    log = list(clean.attrs["cleaning_log"])
    for name in ["train", "test", "train_imputed", "test_imputed"]:
        log.append(snapshot(f"{name}.csv", pd.read_csv(DATA / f"{name}.csv")))
    measured = build_report(raw, pd.DataFrame(log))
    report = REPORT.read_text(encoding="utf-8")
    assert report.startswith(measured), "Re-run scripts/partA_clean_and_audit.py"
    assert "{{" not in report, "Report still contains placeholders"
    assert report.count(NOTES) == 1
    # Check the update on a temporary file, leaving the real discussion untouched.
    with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
        path = Path(folder) / "audit.md"
        discussion = "\n\n## 8. Interpretation (draft)\n\nA note about missing weather.\n"
        path.write_text("Earlier results\n" + NOTES + discussion, encoding="utf-8")
        write_report(measured, path)
        assert path.read_text(encoding="utf-8").split(NOTES)[1] == discussion
    print("PASS | Confidence interval and generated report match the saved data")


def main():
    raw = read_orders()
    cleaned = clean_orders(raw)
    check_order_contract(raw, cleaned)
    check_no_leakage()
    train = check_exports(cleaned)
    check_report(raw, cleaned, train)
    print("Part A checks passed")


if __name__ == "__main__":
    main()
