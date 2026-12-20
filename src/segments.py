"""Part B - customer segmentation with K-Means."""

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import pandas as pd
from src.features import FEATURES_PATH
import joblib

SEGMENT_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
MODEL_DATA_PATH = "data/processed/orders_model.csv"
SEGMENTS_PATH = "data/processed/customer_segments.csv"
SEGMENTER_PATH = "models/segmenter.pkl"
SEGMENT_NAMES = {0: "New Customers", 1: "Loyal Regulars", 2: "Big Spenders"}


def build_customer_table(features):
    """One row per customer with the three segmentation columns."""
    cols = ["customer_id"] + SEGMENT_COLS
    return features[cols].drop_duplicates("customer_id").reset_index(drop=True)


def evaluate_k(scaled, k_values=range(2, 7)):
    """Inertia and silhouette score for each K."""
    rows = []
    for k in k_values:
        # n_init = 10 initial points 10 times
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(scaled)
        rows.append(
            {
                "K": k,
                "inertia": model.inertia_,
                "silhouette": silhouette_score(scaled, labels=labels),
            }
        )
    return pd.DataFrame(rows).set_index("K")


def fit_segments(customers, k=3):
    """Fit the scaler and K-Means, and add a segment column."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(customers[SEGMENT_COLS])
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    customers = customers.copy()
    customers["segment"] = kmeans.fit_predict(scaled)
    return customers, scaler, kmeans


def profile_segments(customers, orders):
    """Size, average behaviour and refund rate of each segment."""
    profile = customers.groupby("segment")[SEGMENT_COLS].mean()
    profile.insert(0, "customers", customers["segment"].value_counts())
    refund_rate = orders.groupby("segment")["refund_requested"].mean()
    profile["refund_rate_pct"] = refund_rate * 100
    return profile


if __name__ == "__main__":
    features = pd.read_csv(FEATURES_PATH)
    customers = build_customer_table(features)
    scaled = StandardScaler().fit_transform(customers[SEGMENT_COLS])
    print(customers.shape)
    print(evaluate_k(scaled).round(4))
    customers, scaler, kmeans = fit_segments(customers)
    orders = features.merge(
        customers[["customer_id", "segment"]], on="customer_id", how="left"
    )
    print(orders.shape)
    print(profile_segments(customers, orders).round(2).to_string())
    orders.to_csv(MODEL_DATA_PATH, index=False)
    customers[["customer_id", "segment"]].to_csv(SEGMENTS_PATH, index=False)
    joblib.dump({"scaler": scaler, "kmeans": kmeans}, SEGMENTER_PATH)
    print("saved")
