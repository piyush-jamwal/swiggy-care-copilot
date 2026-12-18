"""Part A - explaratory data analysis for docs/eda_findings.md."""

import pandas as pd
from src.data import read_orders, to_markdown_table

COLS = [
    "order_value_inr",
    "delivery_distance_km",
    "actual_delivery_min",
    "restaurant_rating",
]

TARGET = "refund_requested"


def load_unique_orders():
    """Raw orders with exact deuplicate rows removed (missing values kept)."""
    return read_orders().drop_duplicates().reset_index(drop=True)


def five_number_summary(df, cols=COLS):
    """Min, Q1, median, Q3, max and skewness for each column."""
    s = df[cols]
    return pd.DataFrame(
        {
            "min": s.min(),
            "max": s.max(),
            "median": s.median(),
            "Q1": s.quantile(0.25),
            "Q3": s.quantile(0.75),
            "skewness": s.skew(),
        }
    )


def iqr_outliers(df, cols=COLS):
    """Fences and outlier counts by the 1.5 x IQR rule."""
    required_data_column_data = df[cols]
    column_wise_q1_q3 = {
        "Q1": required_data_column_data.quantile(0.25),
        "Q3": required_data_column_data.quantile(0.75),
    }
    iqr = column_wise_q1_q3["Q3"] - column_wise_q1_q3["Q1"]
    lower_fence = column_wise_q1_q3["Q1"] - 1.5 * iqr
    higher_fence = column_wise_q1_q3["Q3"] + 1.5 * iqr
    below = (required_data_column_data < lower_fence).sum()
    above = (required_data_column_data > higher_fence).sum()
    return pd.DataFrame(
        {
            "low": lower_fence,
            "high": higher_fence,
            "below": below,
            "above": above,
            "total": below + above,
        }
    ).T


def target_correlations(df, target=TARGET):
    """Correlation of every numeric column with the target, sorted by |r|."""
    num = df.select_dtypes("number")  # selects columns with number data type only
    r = num.corr()[target].drop(target)
    """creates correlation of each column with other columns then filters only for each colum
    with target column and drop target column correlation with itlsef"""
    out = pd.DataFrame({"correlation": r, "abs_correlation": r.abs()})
    return out.sort_values("abs_correlation", ascending=False)


def refund_rate_by(df, col, target=TARGET):
    """Orders, refunds and refund rate (%) per group of col."""
    g = df.groupby(col)[target].agg(orders="count", refund="sum", rate="mean")
    """groupby gives group of unique values with in a column then aggregate the columns"""
    g["refund_rate_pct"] = g.pop("rate") * 100
    return g.sort_values("refund_rate_pct", ascending=False)


if __name__ == "__main__":
    df = load_unique_orders()
    print(f"Rows analysed: {len(df)}\n")
    print(
        "(a) Five-number summary \n" + to_markdown_table(five_number_summary(df)) + "\n"
    )
    print("(b) IQR outliers\n" + to_markdown_table(iqr_outliers(df)) + "\n")
    print(
        "(c) Correlation with refund_requested\n"
        + to_markdown_table(target_correlations(df), 4)
        + "\n"
    )
    for col in ["city_tier", "payment_mode", "weather"]:
        print(
            f"(d) Refund rate by {col} \n"
            + to_markdown_table(refund_rate_by(df, col))
            + "\n"
        )
