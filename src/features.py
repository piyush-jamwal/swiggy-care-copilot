"""Part A - feature engineering on the cleaned orders."""

"""added new features date-time features from order date:
1. order_month,
2. order_dayofweek,
3. is_weekend"""
"""Derived features:
1. delay_min(actual_delivery_min -
promised_eta_min)
2. delay_ratio (delay_min / promised_eta_min),
3. value_per_item (order_value_inr / items_count)"""
"""Add binning feature:
1. distance_band"""
"""ordinal endcoding: for ordering based on type of memebership
1. membership_level_code"""
"""one-hot columns: city_iterm cuisine_ctegory, payment_mode and weather"""

import pandas as pd
from src.data import clean_orders, read_orders

FEATURES_PATH = "data/processed/orders_features.csv"

MEMBERSHIP_CODES = {"Basic": 0, "Silver": 1, "Gold": 2}  # add Silver and Gold, in order

CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": [
        "North Indian",
        "South Indian",
        "Biryani",
        "Fast Food",
        "Desserts",
        "Chinese",
    ],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df):
    """Return a new DataFrame with the model features added."""
    processed_features = df.copy()
    processed_features["order_month"] = processed_features["order_date"].dt.month
    processed_features["order_dayofweek"] = processed_features[
        "order_date"
    ].dt.day_of_week  # Monday = 0, Sunday = 6
    processed_features["is_weekend"] = (
        processed_features["order_date"].dt.day_of_week >= 5
    )
    processed_features["delay_min"] = (
        processed_features["actual_delivery_min"]
        - processed_features["promised_eta_min"]
    )
    processed_features["delay_ratio"] = (
        processed_features["delay_min"] / processed_features["promised_eta_min"]
    )
    processed_features["value_per_item"] = (
        processed_features["order_value_inr"] / processed_features["items_count"]
    )
    # Adding binning features
    processed_features["distance_band"] = pd.cut(
        processed_features["delivery_distance_km"],
        bins=[0, 2, 5, 8, float("inf")],
        labels=["very_near", "near", "medium", "far"],
    )
    processed_features["membership_level_code"] = processed_features[
        "membership_level"
    ].map(MEMBERSHIP_CODES)
    # One-hot columns
    for col, values in CATEGORIES.items():
        for value in values:
            processed_features[f"{col}_{value}"] = (
                value == processed_features[col]
            ).astype(int)
    return processed_features.drop(columns=list(CATEGORIES))


if __name__ == "__main__":
    features = build_features(clean_orders(read_orders()))
    print(features.shape, features.isna().sum().sum())
    print(features["is_weekend"].sum(), round(features["delay_min"].mean(), 2))
    print(features["distance_band"].value_counts(sort=False).to_dict())
    print(features["membership_level_code"].value_counts().to_dict())
    features.to_csv(FEATURES_PATH, index=False)
