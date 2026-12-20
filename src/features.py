"""Checkout features shared by training and prediction."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.cleaning import DATA, SEED

# Only these fields enter the model, even if a full CSV row is passed.
ORDER_INPUTS = [
    "restaurant_id", "order_ts", "city", "items", "order_value_inr",
    "distance_km", "weather", "payment_mode", "promo_used",
]
NUMERIC = [
    "items", "order_value_inr", "distance_km", "promo_used", "rating",
    "avg_prep_min", "price_tier", "hour", "peak_hour", "hour_sin",
    "hour_cos", "restaurant_frequency", "promo_items",
]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
BANDS = ["short", "medium", "long", "distance missing"]


def eta_validation_split(train):
    """Use the same row identities for every ETA validation calculation."""
    return train_test_split(train, test_size=0.2, random_state=SEED)


def distance_band(distance):
    """Keep unavailable distances separate before the numeric imputer runs."""
    groups = pd.cut(distance, [-np.inf, 3, 7, np.inf], labels=BANDS[:3], right=False)
    return groups.astype(object).fillna(BANDS[3])


def build_features(df, freq_counts):
    """Transform raw order rows using a fixed restaurant catalogue and stored counts."""
    orders = df.loc[:, ORDER_INPUTS].copy()
    restaurants = pd.read_csv(DATA / "restaurants.csv")
    features = orders.merge(restaurants, on="restaurant_id", how="left",
                             validate="many_to_one", sort=False)
    features.index = df.index
    hour = pd.to_datetime(features["order_ts"], errors="raise").dt.hour
    features["hour"] = hour
    features["peak_hour"] = hour.between(19, 21).astype(int)
    angle = 2 * np.pi * hour / 24
    features["hour_sin"] = np.sin(angle)
    features["hour_cos"] = np.cos(angle)
    features["restaurant_frequency"] = features["restaurant_id"].map(freq_counts).fillna(0)
    features["promo_items"] = features["promo_used"] * features["items"]
    features["distance_band"] = distance_band(features["distance_km"])
    return features[NUMERIC + CATEGORICAL]


def preprocessing(freq_counts, *, drop_first):
    """Build unfitted steps so each training fold fits its own transformers."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(drop="first" if drop_first else None,
                                 handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ], verbose_feature_names_out=False)
    return [
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("preprocess", columns),
    ]
