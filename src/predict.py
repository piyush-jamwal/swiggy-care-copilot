"""Parts B and F - model loading, predict_one and predict_batch."""

import joblib
import pandas as pd

from src.features import build_features
from src.segments import SEGMENT_COLS, SEGMENTER_PATH, SEGMENTS_PATH
from src.train import MODEL_PATHS, model_features

# Cheapest threshold on the test set (FP = INR 15, FN = INR 120); see
# section 6 of docs/modelling_report.md.
RISK_THRESHOLD = 0.2


def load_model(version="v2"):
    """Load a saved model: "v1" (logistic regression) or "v2" (tuned XGBoost)."""
    return joblib.load(MODEL_PATHS[version])


def add_segment(orders):
    """Add each order's customer segment.

    Known customers are looked up in customer_segments.csv. New customers are
    assigned by the saved scaler + K-Means from their three customer columns.
    """
    lookup = pd.read_csv(SEGMENTS_PATH)
    orders = orders.merge(lookup, on="customer_id", how="left")
    new = orders["segment"].isna()
    if new.any():
        segmenter = joblib.load(SEGMENTER_PATH)
        scaled = segmenter["scaler"].transform(orders.loc[new, SEGMENT_COLS])
        orders.loc[new, "segment"] = segmenter["kmeans"].predict(scaled)
    orders["segment"] = orders["segment"].astype(int)
    return orders


def prepare(orders, model):
    """Cleaned orders -> the exact feature columns the model was trained on."""
    orders = orders.copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"])
    features = add_segment(build_features(orders))
    return model_features(features)[list(model.feature_names_in_)]


def predict_one(order, version="v2"):
    """Refund probability (0 to 1) for one cleaned order given as a dict."""
    model = load_model(version)
    orders = pd.DataFrame([order])  # a table with one row
    X = prepare(orders, model)
    return float(model.predict_proba(X)[0, 1])


def predict_batch(input_csv, output_csv, version="v2"):
    """Score every order in a cleaned-orders CSV and save the probabilities."""
    model = load_model(version)
    orders = pd.read_csv(input_csv)
    orders = orders.drop(columns="refund_requested", errors="ignore")
    out = orders[["order_id"]].copy()
    out["refund_probability"] = model.predict_proba(prepare(orders, model))[
        :, 1
    ].astype(float)
    out["risky"] = (out["refund_probability"] >= RISK_THRESHOLD).astype(int)
    out.to_csv(output_csv, index=False)
    return out


if __name__ == "__main__":
    sample = pd.read_csv("data/processed/orders_clean.csv").iloc[0].to_dict()
    sample.pop("refund_requested")
    print(sample["order_id"], predict_one(sample, "v1"), predict_one(sample, "v2"))
    batch = predict_batch(
        "data/processed/orders_clean.csv", "data/processed/predictions.csv"
    )
    print(batch.shape, batch["risky"].mean().round(4))
