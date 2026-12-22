"""Parts B and F - model loading, predict_one and predict_batch."""

import time
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.features import build_features
from src.segments import SEGMENT_COLS, SEGMENTER_PATH, SEGMENTS_PATH
from src.train import MODEL_PATHS, model_features

# Cheapest threshold on the test set (FP = INR 15, FN = INR 120); see
# section 6 of docs/modelling_report.md.
RISK_THRESHOLD = 0.2


@lru_cache(maxsize=None)
def load_model(version="v2"):
    """Load a saved model: "v1" (logistic regression) or "v2" (tuned XGBoost).

    Cached, so a running API loads each model from disk only once.
    """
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
    orders = pd.read_csv(input_csv)
    out = orders[["order_id"]].copy()
    out["refund_probability"] = score_batch(orders, version)  # computed before writing
    out["risky"] = (out["refund_probability"] >= RISK_THRESHOLD).astype(int)
    out.to_csv(output_csv, index=False)
    return out


def score_batch(orders, version="v2"):
    """In-memory batch probabilities for a DataFrame of cleaned orders (no file I/O)."""
    model = load_model(version)
    orders = orders.drop(columns="refund_requested", errors="ignore")
    return model.predict_proba(prepare(orders, model))[:, 1].astype(float)


def check_agreement(orders, n=20, seed=42):
    """Largest |predict_one - batch| over n random orders (must be < 1e-9)."""
    sample = orders.sample(n, random_state=seed)
    batch = score_batch(sample)
    single = []
    for row in sample.to_dict("records"):
        row.pop("refund_requested", None)
        single.append(predict_one(row))
    return float(np.max(np.abs(np.array(single) - batch)))


def time_modes(input_csv, output_csv, n_single=100):
    """Average ms of n_single predict_one calls and total ms of one predict_batch call."""
    orders = pd.read_csv(input_csv)
    rows = orders.drop(columns="refund_requested").head(n_single).to_dict("records")
    predict_one(rows[0])  # warm-up: load the model once, as a running server would
    start = time.perf_counter()
    for row in rows:
        predict_one(row)
    single_ms = (time.perf_counter() - start) * 1000 / n_single
    start = time.perf_counter()
    batch = predict_batch(input_csv, output_csv)
    batch_ms = (time.perf_counter() - start) * 1000
    return single_ms, batch_ms, len(batch)


if __name__ == "__main__":
    clean = "data/processed/orders_clean.csv"
    sample = pd.read_csv(clean).iloc[0].to_dict()
    sample.pop("refund_requested")
    print(sample["order_id"], predict_one(sample, "v1"), predict_one(sample, "v2"))
    batch = predict_batch(clean, "data/processed/predictions.csv")
    print(batch.shape, batch["risky"].mean().round(4))
    print("largest |predict_one - batch| over 20 orders:",
          check_agreement(pd.read_csv(clean)))
    saved = pd.read_csv("data/processed/predictions.csv")
    print("largest |CSV - batch|:",
          float((saved["refund_probability"] - batch["refund_probability"]).abs().max()))
    single_ms, batch_ms, n = time_modes(clean, "data/processed/predictions.csv")
    print(f"predict_one: {single_ms:.2f} ms per call (average of 100)")
    print(f"predict_batch: {batch_ms:.1f} ms for {n} orders = {batch_ms / n:.4f} ms per order")
