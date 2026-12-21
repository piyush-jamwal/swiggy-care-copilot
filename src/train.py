"""Part B - train/test split, model training, tuning and evaluation."""

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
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


def test_metrics(model, X_test, y_test):
    """Accuracy, precision, recall, F1 and ROC AUC on the test set."""
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]  # chance of class 1 (refund)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
    }


def train_baseline(X_train, y_train):
    """A model that always predicts the most common class (no refund)."""
    return DummyClassifier(strategy="most_frequent").fit(X_train, y_train)


def train_logistic(X_train, y_train):
    """Scaler + logistic regression, both fitted on the training set only."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return model.fit(X_train, y_train)


if __name__ == "__main__":
    orders = pd.read_csv(MODEL_DATA_PATH)
    X, y = make_xy(orders)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(X_train.shape, X_test.shape)
    print(y_train.value_counts().to_dict(), y_test.value_counts().to_dict())
    baseline = train_baseline(X_train, y_train)
    print("baseline", test_metrics(baseline, X_test, y_test))
    logistic = train_logistic(X_train, y_train)
    print(confusion_matrix(y_test, logistic.predict(X_test)))
    print("logistic", test_metrics(logistic, X_test, y_test))
