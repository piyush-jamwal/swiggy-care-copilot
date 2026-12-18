# EDA Findings

All numbers come from running `python -m src.eda`. The analysis uses 4,000 unique
orders: the 80 exact duplicate rows are removed, and missing values are left
unfilled so that they do not distort the summaries.

## (a) Five-number summary

| | min | max | median | Q1 | Q3 | skewness |
|---|---|---|---|---|---|---|
| order_value_inr | 95.00 | 8874.00 | 311.00 | 245.00 | 429.00 | 12.59 |
| delivery_distance_km | 0.40 | 14.00 | 3.70 | 2.40 | 5.40 | 1.06 |
| actual_delivery_min | 13.00 | 290.00 | 49.00 | 39.00 | 59.00 | 2.60 |
| restaurant_rating | 2.50 | 5.00 | 4.10 | 3.70 | 4.40 | -0.14 |

`order_value_inr` is the most skewed column (skewness 12.59) because a few very
large orders, up to INR 8,874, stretch the right tail far beyond the median of
INR 311.

## (b) Outliers by the 1.5 x IQR rule

`low` is the lower fence (Q1 - 1.5 x IQR) and `high` is the upper fence
(Q3 + 1.5 x IQR).

| | order_value_inr | delivery_distance_km | actual_delivery_min | restaurant_rating |
|---|---|---|---|---|
| low | -31.00 | -2.10 | 9.00 | 2.65 |
| high | 705.00 | 9.90 | 89.00 | 5.45 |
| below | 0.00 | 0.00 | 0.00 | 12.00 |
| above | 410.00 | 105.00 | 105.00 | 0.00 |
| total | 410.00 | 105.00 | 105.00 | 12.00 |

- `order_value_inr` has the most outliers: 410 orders (10.25 percent) are above
  INR 705. Only 8 of them are injected extreme values; the rest are ordinary
  expensive orders.
- `delivery_distance_km` and `actual_delivery_min` have 105 outliers each, all
  above the upper fence (more than 9.9 km and more than 89 minutes).
- `restaurant_rating` has 12 outliers, all unusually low ratings below 2.65.

## (c) Correlation with refund_requested

| | correlation | abs_correlation |
|---|---|---|
| actual_delivery_min | 0.3323 | 0.3323 |
| restaurant_rating | -0.1226 | 0.1226 |
| order_hour | 0.0784 | 0.0784 |
| items_count | 0.0503 | 0.0503 |
| avg_order_value_inr | 0.0366 | 0.0366 |
| orders_last_90d | -0.0364 | 0.0364 |
| customer_tenure_days | -0.0175 | 0.0175 |
| delivery_distance_km | 0.0161 | 0.0161 |
| promised_eta_min | 0.0143 | 0.0143 |
| customer_age | -0.0074 | 0.0074 |
| order_value_inr | 0.0032 | 0.0032 |

- `actual_delivery_min` has the strongest correlation (0.3323), a moderate
  positive link: orders that take longer tend to have more refund requests.
- `restaurant_rating` is second (-0.1226), a weak negative link: lower-rated
  restaurants tend to have slightly more refund requests.
- Every other column is below 0.08 in absolute value, so it has almost no linear
  relationship with refunds on its own.

Correlation shows that two columns move together, not that one causes the other.

## (d) Refund rate by group

The overall refund rate is 10.675 percent (427 of 4,000 orders).

### By city_tier

| city_tier | orders | refund | refund_rate_pct |
|---|---|---|---|
| Tier-2 | 817.00 | 107.00 | 13.10 |
| Metro | 3183.00 | 320.00 | 10.05 |

Tier-2 orders have a higher refund rate (13.10 percent) than Metro orders (10.05
percent), although Metro has more refunds in total (320 against 107) because it
has about four times as many orders.

### By payment_mode

| payment_mode | orders | refund | refund_rate_pct |
|---|---|---|---|
| Cash on Delivery | 694.00 | 84.00 | 12.10 |
| Wallet | 406.00 | 46.00 | 11.33 |
| Card | 743.00 | 80.00 | 10.77 |
| UPI | 2157.00 | 217.00 | 10.06 |

Cash on Delivery has the highest refund rate (12.10 percent) and UPI the lowest
(10.06 percent). The gap is only about 2 percentage points, so payment mode
separates refunds less clearly than weather or city tier.

### By weather

| weather | orders | refund | refund_rate_pct |
|---|---|---|---|
| Rain | 770.00 | 113.00 | 14.68 |
| Clear | 3230.00 | 314.00 | 9.72 |

Orders placed in rain have a higher refund rate (14.68 percent) than orders in
clear weather (9.72 percent). This gap of about 5 percentage points is the
largest of the three groupings.
