"""Part B - train/test split, model training, tuning and evaluation."""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.segments import MODEL_DATA_PATH

TARGET = "refund_requested"

# IDs, the raw date, and text columns we already encoded as numbers
DROP_COLS = [
    "order_id",
    "customer_id",
    "order_date",
    "city",
    "membership_level",
    "distance_band",
]


def make_xy(orders):
    """Split the table into features X and target y."""
    X = orders.drop(columns=DROP_COLS + [TARGET])
    for value in [0, 1, 2]:
        X[f"segment_{value}"] = (X["segment"] == value).astype(int)
    X = X.drop(columns="segment")
    return X, orders[TARGET]


def split_data(X, y):
    """80/20 split that keeps the refund share equal in both parts."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


if __name__ == "__main__":
    orders = pd.read_csv(MODEL_DATA_PATH)
    X, y = make_xy(orders)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(X_train.shape, X_test.shape)
    print(y_train.value_counts().to_dict(), y_test.value_counts().to_dict())
