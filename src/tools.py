"""Part E - agent tools. Each returns a dict; bad input gives {"error": ...}."""

import re

import pandas as pd

from src.data import CLEAN_ORDERS_PATH
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDER_ID_RE = re.compile(r"^ORD\d{6}$")  # ORD + exactly six digits
COMPENSATION_POLICY = "P01"

_orders = None


def _load_orders():
    """Read orders_clean.csv once and keep it, indexed by order ID."""
    global _orders
    if _orders is None:
        _orders = pd.read_csv(CLEAN_ORDERS_PATH).set_index("order_id", drop=False)
    return _orders


def _find_order(order_id):
    """The order's row as a dict, or {"error": ...} if the ID is bad or unknown."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id):
        return {
            "error": f"malformed order ID {order_id!r}: expected ORD followed by six digits"
        }
    orders = _load_orders()
    if order_id not in orders.index:
        return {"error": f"order {order_id} not found"}
    return orders.loc[order_id].to_dict()


def get_order_details(order_id):
    """Look an order up in orders_clean.csv.

    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min,
    delay_min, order_value_inr and membership_level, or {"error": ...} when the
    ID is malformed or not found.
    """
    row = _find_order(order_id)
    if "error" in row:
        return row
    return {
        "order_id": row["order_id"],
        "city": row["city"],
        "payment_mode": row["payment_mode"],
        "promised_eta_min": int(row["promised_eta_min"]),
        "actual_delivery_min": int(row["actual_delivery_min"]),
        "delay_min": int(row["actual_delivery_min"] - row["promised_eta_min"]),
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": row["membership_level"],
    }


def check_delay_compensation(order_id):
    """Apply policy P01: delay >= 60 min -> INR 100, >= 30 min -> INR 50, else INR 0.

    Returns order_id, delay_min, compensation_inr and policy_id, or {"error": ...}.
    """
    details = get_order_details(order_id)
    if "error" in details:
        return details
    delay = details["delay_min"]  # the delay from details
    if delay >= 60:  # 60 minutes or more
        amount = 100
    elif delay >= 30:  # 30 minutes or more
        amount = 50
    else:
        amount = 0
    return {
        "order_id": order_id,
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": COMPENSATION_POLICY,
    }


def predict_refund_risk(order_id):
    """Refund-risk probability from models/model_v2.pkl (features built by Part A code).

    Returns order_id, risk_probability, threshold and is_risky
    (probability >= RISK_THRESHOLD), or {"error": ...}.
    """
    row = _find_order(order_id)
    if "error" in row:
        return row
    row.pop("refund_requested", None)  # the label is never a model input
    probability = predict_one(row, version="v2")
    return {
        "order_id": order_id,
        "risk_probability": round(probability, 4),
        "threshold": RISK_THRESHOLD,
        "is_risky": probability >= RISK_THRESHOLD,
    }


def search_policy(query):
    """Top-3 policy chunks for the query (Part D retrieval), each with id, text and score."""
    if not isinstance(query, str) or not query.strip():
        return {"error": "empty query"}
    return {"query": query, "results": retrieve(query, k=3)}


if __name__ == "__main__":
    for oid in [
        "ORD000266",
        "ORD000047",
        "ORD000009",
        "ORD000001",
        "ORD000002",
        "ORD999999",
        "ORD00026",
    ]:
        print(oid, check_delay_compensation(oid))
    print(get_order_details("ORD000266"))
    print(predict_refund_risk("ORD000266"))
    print(
        [
            (r["id"], round(r["score"], 3))
            for r in search_policy("card refund")["results"]
        ]
    )
