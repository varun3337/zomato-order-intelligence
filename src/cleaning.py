"""Deterministic order cleaning and split-specific transformations."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER = ["clear", "rain", "heavy_rain"]
NUMERIC_GAPS = ["distance_km", "prep_time_min", "rider_load"]
GAP_COLUMNS = NUMERIC_GAPS + ["weather"]
WINDOW_START = pd.Timestamp("2026-01-01 00:00")
WINDOW_END = pd.Timestamp("2026-04-30 23:59")
DATA = Path("data")


def read_orders():
    """Keep literal NA visible until the second cleaning step."""
    return pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])


def snapshot(stage, frame):
    """Count all four missing-cell types, including multiple gaps on one order."""
    gaps = frame[GAP_COLUMNS].isna().sum()
    return {
        "Stage": stage,
        "Rows": len(frame),
        "Missing cells": int(gaps.sum()),
        "Distance": int(gaps["distance_km"]),
        "Prep": int(gaps["prep_time_min"]),
        "Load": int(gaps["rider_load"]),
        "Weather": int(gaps["weather"]),
        "Flagged": int(frame["is_value_outlier"].sum()) if "is_value_outlier" in frame else "—",
    }


def canonical_city(series):
    return series.str.strip().str.title().replace({"Bangalore": "Bengaluru"})


def parse_timestamps(series):
    """Separate the two grammars before interpreting any ambiguous day."""
    iso = series.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", na=False)
    dmy = series.str.fullmatch(r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}", na=False)
    assert (iso | dmy).all(), "Unexpected or missing timestamp"
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    result.loc[iso] = pd.to_datetime(series.loc[iso], format="%Y-%m-%d %H:%M", errors="raise")
    result.loc[dmy] = pd.to_datetime(series.loc[dmy], format="%d/%m/%Y %H:%M", errors="raise")
    return result


def assert_clean_orders(frame):
    assert not frame.duplicated().any(), "Duplicate cleaned rows"
    assert frame["order_id"].is_unique, "Conflicting rows for one order ID"
    assert set(frame["city"]) == set(CITIES), "Unexpected city set"
    assert frame["items"].ge(1).all(), "Invalid number of items"
    assert frame["distance_km"].dropna().gt(0).all(), "Nonpositive observed distance"
    assert frame["order_ts"].notna().all(), "Unparsed timestamp"
    assert frame["order_ts"].between(WINDOW_START, WINDOW_END).all(), "Date outside window"
    assert pd.api.types.is_numeric_dtype(frame["order_value_inr"]), "Non-numeric INR"
    assert frame["order_value_inr"].notna().all(), "Missing basket value"
    assert set(frame["weather"].dropna()) <= set(WEATHER), "Unknown weather category"
    assert set(frame["cancelled"]) == {0, 1}, "Expected a binary target"


def clean_orders(df):
    """Return cleaned orders. The five snapshots travel in attrs['cleaning_log']."""
    log = [snapshot("Raw", df)]

    # 1. Identify exact copies before changing any fields.
    orders = df.drop_duplicates(keep="first").copy()
    log.append(snapshot("1. Exact duplicates removed", orders))

    # 2. Resolve the text sentinel only after recording the raw missing count.
    orders["city"] = canonical_city(orders["city"])
    orders["weather"] = orders["weather"].str.strip().replace({"NA": pd.NA})
    for column in ["order_ts", "order_value_inr", "payment_mode"]:
        orders[column] = orders[column].astype("string").str.strip()
    log.append(snapshot("2. Strings standardised", orders))

    # 3. Raise on malformed currency or timestamps instead of hiding a parse error.
    value = orders["order_value_inr"].str.removeprefix("INR ").str.replace(",", "", regex=False)
    orders["order_value_inr"] = pd.to_numeric(value, errors="raise").astype(float)
    orders["order_ts"] = parse_timestamps(orders["order_ts"])
    log.append(snapshot("3. Types corrected", orders))

    # 4. A missing distance is not evidence of a negative distance.
    invalid = orders["items"].eq(0) | orders["distance_km"].lt(0).fillna(False)
    orders = orders.loc[~invalid].reset_index(drop=True)
    log.append(snapshot("4. Impossible orders removed", orders))
    assert_clean_orders(orders)
    orders.attrs["cleaning_log"] = log
    return orders


def training_fences(train):
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    return {"Q1": q1, "Q3": q3, "IQR": iqr, "Lower": q1 - 1.5 * iqr, "Upper": q3 + 1.5 * iqr}


def flag_outliers(train, test):
    """Fit one pair of fences. Leave every observed basket untouched."""
    fences = training_fences(train)

    def flag(frame):
        inside = frame["order_value_inr"].between(fences["Lower"], fences["Upper"])
        return frame.assign(is_value_outlier=(~inside).astype("int8"))

    return flag(train), flag(test)


def training_fills(train):
    values = train[NUMERIC_GAPS].median().to_dict()
    values["weather"] = train["weather"].mode().iloc[0]
    return values


def impute_train_test(train, test):
    """Only the audit exports use these precomputed fills."""
    fills = training_fills(train)
    train_full, test_full = train.fillna(fills), test.fillna(fills)
    assert not train_full.isna().any().any(), "Missing values in imputed train"
    assert not test_full.isna().any().any(), "Missing values in imputed test"
    return train_full, test_full


def split_and_export(orders):
    """Split before calculating any fitted values and persist both CSV pairs."""
    train, test = train_test_split(
        orders, test_size=0.2, stratify=orders["cancelled"], random_state=SEED
    )
    assert set(train["order_id"]).isdisjoint(test["order_id"]), "Split overlap"
    assert len(train) + len(test) == len(orders), "Rows lost during split"

    train, test = flag_outliers(train, test)
    train_full, test_full = impute_train_test(train, test)
    frames = {
        "train": train,
        "test": test,
        "train_imputed": train_full,
        "test_imputed": test_full,
    }
    log = list(orders.attrs["cleaning_log"])
    for name, frame in frames.items():
        frame.to_csv(DATA / f"{name}.csv", index=False, date_format="%Y-%m-%d %H:%M")
        log.append(snapshot(f"{name}.csv", frame))
    return pd.DataFrame(log)
