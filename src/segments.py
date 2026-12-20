"""Part B - customer segmentation with K-Means."""

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import pandas as pd
from src.features import FEATURES_PATH

SEGMENT_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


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


if __name__ == "__main__":
    features = pd.read_csv(FEATURES_PATH)
    customers = build_customer_table(features)
    scaled = StandardScaler().fit_transform(customers[SEGMENT_COLS])
    print(customers.shape)
    print(evaluate_k(scaled).round(4))
