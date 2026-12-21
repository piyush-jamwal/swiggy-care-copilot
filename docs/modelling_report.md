# Modelling Report

## 1. Customer segments

### Choosing K

K-Means was fitted on the standardised customer table (1,048 customers) with `random_state=42`.

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.30 | 0.5770 |
| 6 | 260.36 | 0.4918 |

We chose K=3 after comparing inertia and silhouette score for K=2 to 6. K=3 has the highest silhouette score (0.70), so its clusters are the best separated. Inertia falls by 1,008 from K=2 to K=3 but by only 103 from K=3 to K=4, so the elbow is at K=3. K=6 has the lowest inertia (260.36), but inertia tends to fall as K grows, and its silhouette score is the lowest (0.49).

### Segment profiles

The first three averages are per customer. The refund rate is per order, using all 4,000 orders.

| Segment | Name | Customers | Orders in last 90 days | Average order value (INR) | Tenure (days) | Refund rate (%) |
|---|---|---|---|---|---|---|
| 0 | New Customers | 366 | 2.22 | 325.95 | 60.99 | 11.41 |
| 1 | Loyal Regulars | 412 | 14.00 | 278.58 | 704.57 | 9.90 |
| 2 | Big Spenders | 270 | 5.12 | 740.00 | 510.99 | 12.78 |

- **New Customers** joined about two months ago and have ordered only about twice.
- **Loyal Regulars** order most often, have the longest tenure and have the lowest refund rate.
- **Big Spenders** spend more than twice as much per order as the other groups and have the highest refund rate.

## 2. Train/test split

Features come from `data/processed/orders_model.csv`. We removed the target, the IDs, the raw date and the text columns that already have numeric versions (`order_id`, `customer_id`, `order_date`, `city`, `membership_level`, `distance_band`). The segment was one-hot encoded into `segment_0`, `segment_1` and `segment_2`, which leaves 36 feature columns.

The split is 80/20, stratified on `refund_requested`, with `random_state=42`.

| Set | Orders | No refund (0) | Refund (1) | Refund share |
|---|---|---|---|---|
| Train | 3,200 | 2,858 | 342 | 10.69% |
| Test | 800 | 715 | 85 | 10.63% |

## 3. Baseline and logistic regression

### Baseline: always predict "no refund"

`DummyClassifier(strategy="most_frequent")` on the test set: accuracy 0.8938, precision 0.0, recall 0.0, F1 0.0, ROC AUC 0.5.

Only 10.6% of test orders have a refund, so a model that always predicts "no refund" is right 89.4% of the time while catching none of the 85 refunds (recall 0). Accuracy rewards guessing the common class, so it hides the failure that matters to Swiggy.

### Logistic regression

A pipeline of `StandardScaler` and `LogisticRegression(max_iter=1000)`. Both are fitted on the training set only, so no test data leaks into the scaling.

Confusion matrix on the test set (rows = actual, columns = predicted):

| | Predicted no refund | Predicted refund |
|---|---|---|
| **Actual no refund** | 713 (TN) | 2 (FP) |
| **Actual refund** | 67 (FN) | 18 (TP) |

| Metric | Value |
|---|---|
| Accuracy | 0.9138 |
| Precision | 0.9000 |
| Recall | 0.2118 |
| F1 | 0.3429 |
| ROC AUC | 0.7901 |

Logistic regression's recall is only 0.21 because it flags an order only when the refund probability is above 0.5, and few orders cross that line when refunds are this rare.

## 4. Random forest and XGBoost

Both use default settings with `random_state=42`. The random forest uses `oob_score=True`, and XGBoost uses `eval_metric="logloss"`. Cross-validation is 5-fold stratified (`shuffle=True, random_state=42`) on the training set only. The test columns use the 0.5 threshold.

| Model | Accuracy | Precision | Recall | F1 | Test ROC AUC | CV ROC AUC mean | CV ROC AUC std | Train ROC AUC | Overfitting gap (train − CV) |
|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 0.9138 | 0.9000 | 0.2118 | 0.3429 | 0.7901 | 0.7636 | 0.0245 | 0.7867 | 0.0230 |
| Random forest | 0.9112 | 0.9375 | 0.1765 | 0.2970 | 0.7272 | 0.7337 | 0.0247 | 1.0000 | 0.2663 |
| XGBoost | 0.9025 | 0.6296 | 0.2000 | 0.3036 | 0.6929 | 0.7169 | 0.0311 | 1.0000 | 0.2831 |

The random forest's out-of-bag score is 0.9028. This is accuracy, so like the baseline it mostly reflects the 89% of orders without a refund.

**Overfitting:** logistic regression has a gap of only 0.02, so it generalises well. Both tree models score a perfect 1.000 on the training data but about 0.72–0.73 in cross-validation, a gap of 0.27–0.28. With default settings, the trees grow until they memorise the training orders, noise included. Task 5 tunes them to reduce this.

## 5. Hyperparameter tuning

Both searches use 5-fold stratified cross-validation on the training set and `scoring="roc_auc"`. We chose ROC AUC because refunds are rare, so accuracy would mislead us, and because ROC AUC does not depend on the 0.5 threshold, which we change in task 6.

| | Random forest | XGBoost |
|---|---|---|
| Search | `GridSearchCV` (every combination) | `RandomizedSearchCV`, `n_iter=20`, `random_state=42` |
| Grid | `n_estimators` [100, 300], `max_depth` [3, 5, 8], `min_samples_leaf` [1, 5, 20] | `max_depth` [2, 3, 4, 5], `learning_rate` [0.01, 0.05, 0.1, 0.2], `n_estimators` [100, 200, 400], `subsample` [0.7, 0.85, 1.0], `min_child_weight` [1, 5, 10] |
| Combinations | 2 × 3 × 3 = 18 (90 fits) | 4 × 4 × 3 × 3 × 3 = 432 possible, 20 tried (100 fits) |
| `best_params_` | `max_depth=5`, `min_samples_leaf=5`, `n_estimators=100` | `max_depth=3`, `learning_rate=0.01`, `n_estimators=200`, `subsample=0.7`, `min_child_weight=5` |
| Best CV ROC AUC (mean ± std) | 0.7656 ± 0.0290 | **0.7722 ± 0.0298** |
| Train ROC AUC | 0.8437 | 0.8213 |
| Overfitting gap (train − CV) | 0.0781 (was 0.2663) | 0.0491 (was 0.2831) |

Test metrics of each `best_estimator_` (threshold 0.5):

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Tuned random forest | 0.9125 | 1.0000 | 0.1765 | 0.3000 | 0.7752 |
| Tuned XGBoost | 0.9138 | 1.0000 | 0.1882 | 0.3168 | 0.7908 |

**Champion: tuned XGBoost.** It has the highest CV ROC AUC (0.7722), above the tuned random forest (0.7656) and untuned logistic regression (0.7636). We chose it by CV score, not test score, so the test set stays a fair final check. Both best settings limit the trees (shallow depth, larger leaves, small learning rate), which cut the overfitting gap to under 0.08.
