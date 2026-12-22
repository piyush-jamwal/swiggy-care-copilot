# Model Registry

Refund-risk models for Part B. Both were trained on the 3,200-order training split of `data/processed/orders_model.csv` (80/20 stratified, `random_state=42`) and scored on the 800-order test split at the default 0.5 threshold. In production we use `RISK_THRESHOLD = 0.2` (`src/predict.py`).

| Version | File | Training data file | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---|---|---|
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | `StandardScaler` + `LogisticRegression` (best untuned model by CV ROC AUC, 0.7636) | `max_iter=1000`, default L2 (`l1_ratio=0`, `alpha=1.0`) | 0.7901 | 0.3429 | 2026-12-21 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | `XGBClassifier`, tuned with `RandomizedSearchCV` (champion, CV ROC AUC 0.7722) | `max_depth=3`, `learning_rate=0.01`, `n_estimators=200`, `subsample=0.7`, `min_child_weight=5`, `eval_metric="logloss"`, `random_state=42` | 0.7908 | 0.3168 | 2026-12-21 |

Load with `load_model("v1")` or `load_model("v2")` from `src/predict.py`.
