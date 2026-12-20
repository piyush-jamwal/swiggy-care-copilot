# Swiggy Care Copilot

## Overview

## Setup

## How to reproduce

## Repository layout

## Versions used

| Component | Version |
|---|---|
| Python | 3.12.7 |
| NumPy | 2.5.5 |
| pandas | 3.1.2 |
| scikit-learn | 1.10.0 |
| XGBoost | 3.4.1 |
| joblib | 1.6.0 |

The brief's reference run used pandas 3.1.1. With pandas 3.1.2 the generated data
matches every reference count in the brief: `orders.csv` has 4,080 rows and 21
columns, with 80 exact duplicates, 4,000 unique orders and 1,048 customers;
`restaurant_rating` has 169 missing values and `customer_age` 195 (165 and 189
after removing duplicates); 427 refunds (10.675 percent); 8 injected outliers;
`tickets.csv` has 900 rows, 150 per category; `policies.md` has 12 policies.
