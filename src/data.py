"""Part A - reading, auditing and cleaning orders and tickets."""
import pandas as pd

RAW_ORDERS_PATH = "data/raw/orders.csv"
RAW_TICKETS_PATH = "data/raw/tickets.csv"


def read_orders(path=RAW_ORDERS_PATH):
    """Read the orders CSV and return it as a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path=RAW_TICKETS_PATH):
    """Read the tickets CSV and return it as a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df):
    """Audit an orders DataFrame.

    Returns a dictionary with:
      shape        - (rows, columns)
      dtypes       - Series: data type of every column
      missing      - Series: count of missing values per column
      n_duplicates - number of fully duplicated rows (copies after the first)
      describe     - DataFrame: df.describe() for the numeric columns
    """
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "n_duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def to_markdown_table(df, float_digits=2):
    """Render a DataFrame as a Markdown table (index becomes the first column)."""
    def fmt(v):
        if isinstance(v, float):
            return f"{v:.{float_digits}f}"
        return str(v)

    header = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "---|" * len(header)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [fmt(v) for v in row]) + " |")
    return "\n".join(lines)


def audit_to_markdown(audit):
    """Format the result of audit_orders as Markdown sections with tables."""
    rows, cols = audit["shape"]
    columns = pd.DataFrame({"dtype": audit["dtypes"], "missing": audit["missing"]})
    columns.index.name = "column"
    return "\n".join([
        "### Shape",
        "",
        f"{rows:,} rows x {cols} columns.",
        "",
        "### Fully duplicated rows",
        "",
        f"{audit['n_duplicates']} rows are exact duplicates of an earlier row.",
        "",
        "### Data types and missing values per column",
        "",
        to_markdown_table(columns),
        "",
        "### Numeric summary (`df.describe()`)",
        "",
        to_markdown_table(audit["describe"].T.rename_axis("column")),
    ])


if __name__ == "__main__":
    print(audit_to_markdown(audit_orders(read_orders())))
