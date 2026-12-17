# Data Audit

## 1. Raw orders audit

Produced by `audit_orders(read_orders("data/raw/orders.csv"))` in `src/data.py`.
Regenerate this section with:

```bash
python -m src.data
```

Environment: Python 3.12.7, NumPy 2.5.5, pandas 3.1.2. With these versions the raw
file matches every reference count in the brief.

### Shape

4,080 rows x 21 columns.

### Fully duplicated rows

80 rows are exact duplicates of an earlier row. Removing them leaves 4,000 unique
orders from 1,048 distinct customers.

### Data types and missing values per column

| column | dtype | missing |
|---|---|---|
| order_id | str | 0 |
| customer_id | str | 0 |
| order_date | str | 0 |
| order_hour | int64 | 0 |
| city | str | 0 |
| city_tier | str | 0 |
| cuisine_category | str | 0 |
| membership_level | str | 0 |
| payment_mode | str | 0 |
| weather | str | 0 |
| items_count | int64 | 0 |
| order_value_inr | int64 | 0 |
| delivery_distance_km | float64 | 0 |
| promised_eta_min | int64 | 0 |
| actual_delivery_min | int64 | 0 |
| restaurant_rating | float64 | 169 |
| customer_age | float64 | 195 |
| customer_tenure_days | int64 | 0 |
| orders_last_90d | int64 | 0 |
| avg_order_value_inr | int64 | 0 |
| refund_requested | int64 | 0 |

Only two columns have missing values: `restaurant_rating` (169) and `customer_age`
(195). `order_date` is read as text (`str`) in DD-MM-YYYY form and must be
converted to a datetime during cleaning. pandas 3 shows text columns as `str`
(older versions showed `object`).

### Numeric summary (`df.describe()`)

| column | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| order_hour | 4080.00 | 17.28 | 3.78 | 10.00 | 14.00 | 18.00 | 20.00 | 23.00 |
| items_count | 4080.00 | 3.59 | 1.58 | 1.00 | 2.00 | 3.00 | 5.00 | 9.00 |
| order_value_inr | 4080.00 | 397.34 | 370.40 | 95.00 | 244.75 | 312.00 | 430.00 | 8874.00 |
| delivery_distance_km | 4080.00 | 4.13 | 2.37 | 0.40 | 2.40 | 3.70 | 5.40 | 14.00 |
| promised_eta_min | 4080.00 | 36.51 | 9.92 | 15.00 | 29.00 | 35.00 | 42.00 | 80.00 |
| actual_delivery_min | 4080.00 | 50.96 | 18.84 | 13.00 | 39.00 | 49.00 | 59.00 | 290.00 |
| restaurant_rating | 3911.00 | 4.08 | 0.49 | 2.50 | 3.70 | 4.10 | 4.40 | 5.00 |
| customer_age | 3885.00 | 40.80 | 13.89 | 18.00 | 28.00 | 41.00 | 53.00 | 65.00 |
| customer_tenure_days | 4080.00 | 557.57 | 293.42 | 3.00 | 417.75 | 588.00 | 755.00 | 1309.00 |
| orders_last_90d | 4080.00 | 10.91 | 5.78 | 1.00 | 5.00 | 13.00 | 15.00 | 22.00 |
| avg_order_value_inr | 4080.00 | 370.72 | 184.17 | 156.00 | 262.00 | 298.50 | 355.00 | 963.00 |
| refund_requested | 4080.00 | 0.11 | 0.31 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |

These statistics include the 80 duplicate rows, because the audit runs on the raw
file. Two signs of outliers: `order_value_inr` has a maximum of 8,874 INR
against a 75th percentile of 430 INR (the injected outliers), and
`actual_delivery_min` reaches 290 minutes against a 75th percentile of 59.

## 2. Cleaning choices

_To be completed in Part A task 5 (`clean_orders`)._

## 3. Feature engineering choices

_To be completed in Part A task 6 (`build_features`)._
