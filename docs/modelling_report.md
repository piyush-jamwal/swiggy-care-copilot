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
