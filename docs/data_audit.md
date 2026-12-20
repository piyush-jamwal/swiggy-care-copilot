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

Done by `clean_orders(df)` in `src/data.py`, which writes
`data/processed/orders_clean.csv`. The raw file is never changed.

| Step | Choice | Result |
|---|---|---|
| Duplicates | Remove exact duplicate rows, keep the first | 4,080 rows become 4,000 |
| `order_date` | Convert to datetime with the format `%d-%m-%Y` | 2026-01-01 to 2026-06-30 |
| `restaurant_rating` | Fill 165 missing values with the median | 4.1 |
| `customer_age` | Fill 189 missing values with the median | 41 |
| `order_value_inr` | Flag IQR outliers in `is_high_value_order` | 410 orders flagged |

The cleaned table has 4,000 rows and 22 columns, no missing values and no
duplicate `order_id`.

**Duplicates.** The 80 repeated rows match another row in every column, including
`order_id`, so they are the same order recorded twice. Keeping them would count
those orders twice.

**Dates.** An explicit format is used because a date such as 03-04-2026 could be
read as 3 April or 4 March.

**Missing `restaurant_rating`: median (4.1).** Ratings have a slight left tail
(skewness -0.14) and 12 unusually low values, which affect the median less than
the mean (4.08). The data has no restaurant identifier, so a median per restaurant
is not possible.

**Missing `customer_age`: median (41).** Age is almost symmetric (skewness -0.01),
so the mean (40.87) and median nearly agree. The median is used because it is a
whole-number age, like the other values in the column.

**High order values: flagged, not deleted.** The IQR fences are INR -31 and INR
705, and 410 orders (10.25 percent) are above the upper fence. Only 8 of them are
injected extreme values. Deleting all 410 would be wrong here because most are
ordinary expensive orders, and the system must also handle such orders in use.

## 3. Feature engineering choices

Done by `build_features(df)` in `src/features.py`, which writes
`data/processed/orders_features.csv` with 4,000 rows, 40 columns and no missing
values.

| Group | Columns |
|---|---|
| Date-time | `order_month`, `order_dayofweek` (Monday = 0, Sunday = 6), `is_weekend` |
| Derived | `delay_min`, `delay_ratio`, `value_per_item` |
| Binned | `distance_band` |
| Ordinal | `membership_level_code` |
| One-hot (14 columns) | `city_tier`, `cuisine_category`, `payment_mode`, `weather` |

`order_id`, `customer_id` and `refund_requested` are kept for later joins and for
the target.

**Distance bands.** The bin edges are 0, 2, 5, 8 and infinity (km). Each band
includes its upper edge.

| Band | Range (km) | Orders |
|---|---|---|
| very_near | above 0, up to 2 | 758 |
| near | above 2, up to 5 | 2,065 |
| medium | above 5, up to 8 | 898 |
| far | above 8 | 279 |

Distances in the data run from 0.4 to 14.0 km, so every row lands in a band. The
last band is open-ended so that longer distances in new orders also land in a band.

**Membership code.** The mapping is Basic = 0, Silver = 1, Gold = 2 (677, 1,107 and
2,216 orders). An alphabetical encoding would give Basic = 0, Gold = 1, Silver = 2,
which places Gold below Silver. A model would then read Silver as the highest level,
although Gold members order the most.

**One-hot columns.** These four columns have no natural order, so each value gets
its own 0/1 column. The values are listed explicitly in the code so that a single
order produces the same columns as the full table.

**Why scaling is not done here.** Scaling uses the mean and standard deviation of
the data it is fitted on. Fitting it on all rows would let information from the test
set reach the model, so in Part B the scaler is fitted on the training part only.

**Known simplification.** The medians and the IQR fence in cleaning (Part A), and the
customer segments (Part B), are computed on all rows, including rows that later
become the test set. This is by design in the brief, and it means the test set is not
completely unseen by those steps.
