"""Two-sample drift checks with training quantiles fixed for both comparisons."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import ORDER_INPUTS

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER = ["clear", "rain", "heavy_rain", "missing"]


def psi(ref_counts, counts):
    ref = np.asarray(ref_counts, float)
    obs = np.asarray(counts, float)
    ref /= ref.sum()
    obs /= obs.sum()
    ref[ref == 0] = 1e-4
    obs[obs == 0] = 1e-4
    return float(np.sum((obs - ref) * np.log(obs / ref)))


def verdict(value):
    if value < 0.1:
        return "no drift"
    return "monitor" if value <= 0.2 else "significant drift"


def shift(test):
    copy = test.copy()
    copy["distance_km"] = copy.distance_km + 4
    heavy = copy.weather.fillna("missing").eq("heavy_rain")
    target = round(len(copy) * 0.25)
    candidates = copy.index[~heavy].to_numpy()
    chosen = np.random.default_rng(42).choice(candidates, target - int(heavy.sum()), replace=False)
    copy.loc[chosen, "weather"] = "heavy_rain"
    assert (copy.weather == "heavy_rain").sum() == target
    return copy


def compare(train, current):
    rows = []
    for key in NUMERIC:
        ref = train[key].dropna().to_numpy()
        obs = current[key].dropna().to_numpy()
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
        assert len(edges) >= 2
        # Include shifted values beyond the old range in the two outer bins.
        edges[0], edges[-1] = -np.inf, np.inf
        left, right = np.histogram(ref, edges)[0], np.histogram(obs, edges)[0]
        assert left.sum() == len(ref) and right.sum() == len(obs)
        ks, p = ks_2samp(ref, obs, method="asymp")
        score = psi(left, right)
        used = "model input" if key in ORDER_INPUTS else "not a model feature"
        rows.append([key, used, len(edges) - 1, f"{ks:.6f}", f"{p:.5g}", score, verdict(score)])
    counts = [df.weather.fillna("missing").value_counts().reindex(WEATHER, fill_value=0)
              for df in [train, current]]
    assert [sum(c) for c in counts] == [len(train), len(current)]
    score = psi(*counts)
    rows.append(["weather", "model input", 4, "n/a", "n/a", score, verdict(score)])
    return rows


def drift(train, test):
    shifted = shift(test)
    base, changed = compare(train, test), compare(train, shifted)
    assert all(row[5] <= 0.2 for row in base)
    assert next(row[5] for row in changed if row[0] == "distance_km") > 0.2
    for rows in (base, changed):
        assert len(rows) == 7 and rows[5][2] == 1 and rows[5][5] == 0
    return base, changed, shifted


if __name__ == "__main__":
    train, test = [pd.read_csv(f"data/{name}.csv") for name in ("train", "test")]
    a, b, shifted = drift(train, test)
    for name, rows in [("original", a), ("shifted", b)]:
        for row in rows:
            print(name, *row, sep=" | ")
    print("Heavy rain before and after", test.weather.eq("heavy_rain").sum(),
          shifted.weather.eq("heavy_rain").sum())
