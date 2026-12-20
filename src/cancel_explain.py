"""Explain the XGBoost candidate on its raw log-odds scale."""

import numpy as np
import pandas as pd
import shap

from src.cancel import probabilities
from src.features import ORDER_INPUTS


def describe(name, value, row):
    """Translate a transformed feature back into a checkout fact for operations."""
    for field in ("weather", "payment_mode", "distance_band", "city", "cuisine"):
        if name.startswith(field + "_"):
            level = name[len(field) + 1:].replace("_", " ")
            if level == "cod":
                level = "cash on delivery"
            label = {"weather": "weather", "payment_mode": "payment",
                     "distance_band": "distance band", "city": "city", "cuisine": "cuisine"}[field]
            if field == "weather" and pd.isna(row.weather):
                return "the filled-in weather category"
            if field == "payment_mode" and level == "cash on delivery":
                return "cash on delivery" if value else "paying electronically"
            if field == "weather":
                return level if value else f"the absence of {level}"
            return f"the {level} {label} indicator"
    if name == "distance_km":
        return ("the filled-in distance" if pd.isna(row.distance_km)
                else f"the {row.distance_km:g} km trip")
    if name == "order_value_inr":
        return f"the INR {row.order_value_inr:g} basket"
    if name == "promo_used":
        return "the promotion" if row.promo_used else "the absence of a promotion"
    terms = {"items": "the number of items", "hour": "the order hour",
             "peak_hour": "the peak-hour indicator", "hour_sin": "the time of day",
             "hour_cos": "the time of day", "restaurant_frequency": "the restaurant's order count",
             "avg_prep_min": "the restaurant's typical preparation time",
             "rating": "the restaurant rating", "price_tier": "the restaurant's price tier",
             "promo_items": "the combination of basket size and promotion use"}
    return terms[name]


def explain(pipeline, test):
    x = pipeline[:2].transform(test[ORDER_INPUTS])
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    model = pipeline.named_steps["model"]
    scores = probabilities(pipeline, test)
    margins = model.predict(x, output_margin=True).astype(float)
    explainer = shap.TreeExplainer(model, model_output="raw")
    contributions = np.asarray(explainer.shap_values(x), dtype=float)
    base = float(np.asarray(explainer.expected_value).item())
    assert contributions.shape == x.shape
    reconstructed = base + contributions.sum(axis=1)
    errors = np.abs(reconstructed - margins)
    np.testing.assert_allclose(reconstructed, margins, atol=1e-4, rtol=0)

    means = np.abs(contributions).mean(axis=0)
    top = np.argsort(-means, kind="stable")[:5]
    importance = pd.DataFrame({"Feature": names[top], "Mean absolute SHAP": means[top]})
    cases = {
        "Highest": np.argmax(scores),
        "Near median": np.argmin(np.abs(scores - np.median(scores))),
        "Lowest": np.argmin(scores),
    }
    assert len(set(cases.values())) == 3
    summary, effects, observations = [], [], []
    for label, pos in cases.items():
        row = test.iloc[pos]
        phi = contributions[pos]
        assert abs(base + phi.sum() - margins[pos]) <= 1e-4
        summary.append({
            "Case": label, "Order": int(row.order_id), "Score": f"{scores[pos]:.8f}",
            "Base": f"{base:.9f}", "All SHAP": f"{phi.sum():.9f}",
            "Base + all SHAP": f"{reconstructed[pos]:.9f}", "Raw margin": f"{margins[pos]:.9f}",
            "Absolute error": f"{errors[pos]:.8g}", "Check": "PASS",
        })
        top_three = np.argsort(-np.abs(phi), kind="stable")[:3]
        for index in top_three:
            effects.append({"Order": int(row.order_id), "Feature": names[index],
                            "Signed SHAP": f"{phi[index]:+.7f}"})
        first, second = top_three[:2]
        reason = describe(names[first], x[pos, first], row)
        other = describe(names[second], x[pos, second], row)
        direction = "raised" if phi[first] > 0 else "lowered"
        if np.sign(phi[first]) == np.sign(phi[second]):
            message = f"{reason} and {other} both {direction} the estimated cancellation risk"
        else:
            message = f"{reason} {direction} the estimated cancellation risk, while {other} offset part of that effect"
        observations.append(f"For order {int(row.order_id)}, {message}.")
    return importance, pd.DataFrame(summary), pd.DataFrame(effects), observations
