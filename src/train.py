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
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier
from src.segments import MODEL_DATA_PATH
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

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

RF_GRID = {
    "n_estimators": [100, 300],
    "max_depth": [3, 5, 8],
    "min_samples_leaf": [1, 5, 20],
}

XGB_SPACE = {
    "max_depth": [2, 3, 4, 5],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "n_estimators": [100, 200, 400],
    "subsample": [0.7, 0.85, 1.0],
    "min_child_weight": [1, 5, 10],
}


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


def train_forest(X_train, y_train):
    """Random forest; oob_score=True also scores each tree on the orders it never saw."""
    model = RandomForestClassifier(oob_score=True, random_state=42)
    return model.fit(X_train, y_train)


def train_xgboost(X_train, y_train):
    """Gradient-boosted trees."""
    model = XGBClassifier(random_state=42, eval_metric="logloss")
    return model.fit(X_train, y_train)


CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def cv_roc_auc(model, X_train, y_train):
    """5-fold stratified cross-validated ROC AUC on the training set."""
    scores = cross_val_score(model, X_train, y_train, cv=CV, scoring="roc_auc")
    return scores.mean(), scores.std()


def compare_models(models, X_train, y_train, X_test, y_test):
    """One row per model: test metrics, CV ROC AUC and the overfitting gap."""
    rows = []
    for name, model in models.items():
        train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
        cv_mean, cv_std = cv_roc_auc(model, X_train, y_train)
        rows.append(
            {
                "model": name,
                **test_metrics(model, X_test, y_test),
                "cv_roc_auc_mean": cv_mean,
                "cv_roc_auc_std": cv_std,
                "train_roc_auc": train_auc,
                "overfit_gap": train_auc - cv_mean,
            }
        )
    return pd.DataFrame(rows).set_index("model")


def tune_forest(X_train, y_train):
    """Try every combination in RF_GRID with 5-fold CV."""
    search = GridSearchCV(
        RandomForestClassifier(oob_score=True, random_state=42),
        RF_GRID,
        cv=CV,
        scoring="roc_auc",
        n_jobs=-1,
    )
    return search.fit(X_train, y_train)


def tune_xgboost(X_train, y_train):
    """Try 20 random combinations from XGB_SPACE with 5-fold CV."""
    search = RandomizedSearchCV(
        XGBClassifier(random_state=42, eval_metric="logloss"),
        XGB_SPACE,
        n_iter=20,
        cv=CV,
        scoring="roc_auc",
        random_state=42,
        n_jobs=-1,
    )
    return search.fit(X_train, y_train)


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

    forest = train_forest(X_train, y_train)
    xgboost = train_xgboost(X_train, y_train)
    print("random forest OOB score:", round(forest.oob_score_, 4))
    models = {"logistic": logistic, "random_forest": forest, "xgboost": xgboost}
    print(compare_models(models, X_train, y_train, X_test, y_test).round(4).to_string())
    for name, search in [
        ("forest", tune_forest(X_train, y_train)),
        ("xgboost", tune_xgboost(X_train, y_train)),
    ]:
        print(name, search.best_params_, round(search.best_score_, 4))
        print(test_metrics(search.best_estimator_, X_test, y_test))
