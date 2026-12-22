"""Part F - send real requests to the running API and print them for docs/api_log.md.

Start the server first:  uvicorn app:app --host 127.0.0.1 --port 8000
Then run:               python -m src.api_requests
"""

import json
import time

import httpx
import pandas as pd

BASE_URL = "http://127.0.0.1:8000"


def order_payload(order_id):
    """One real cleaned order as the /predict-risk JSON body."""
    orders = pd.read_csv("data/processed/orders_clean.csv")
    row = orders[orders["order_id"] == order_id].iloc[0].to_dict()
    row.pop("refund_requested")
    return json.loads(json.dumps(row, default=lambda v: v.item()))


def call(client, method, path, body=None):
    start = time.perf_counter()
    response = client.request(method, BASE_URL + path, json=body)
    ms = (time.perf_counter() - start) * 1000
    return response, ms


def as_markdown(method, path, body, response, ms):
    lines = [f"**{method} {path}**: HTTP {response.status_code}, {ms:.1f} ms "
             f"(server {response.headers.get('X-Process-Time-ms')} ms)", ""]
    if body is not None:
        lines += ["Request:", "```json", json.dumps(body, indent=2), "```"]
    lines += ["Response:", "```json", json.dumps(response.json(), indent=2), "```", ""]
    return "\n".join(lines)


def requests_to_send():
    bad_order = order_payload("ORD000266")
    bad_order.update({"order_hour": 27, "payment_mode": "Bitcoin"})
    del bad_order["customer_id"]
    return [
        ("GET", "/health", None),
        ("POST", "/predict-risk", order_payload("ORD000266")),
        ("POST", "/predict-risk", order_payload("ORD001627")),
        ("POST", "/predict-risk", order_payload("ORD000002")),
        ("POST", "/predict-risk", bad_order),
        ("POST", "/triage", {"text": "My biryani came 70 minutes late and it was cold"}),
        ("POST", "/triage", {"text": "Money got deducted but the order failed"}),
        ("POST", "/triage", {"text": "They forgot to include the raita in my order"}),
        ("POST", "/triage", {"text": "   "}),
        ("POST", "/ask", {"session_id": "demo-1", "message": "Hi, I am Aarav from Pune."}),
        ("POST", "/ask", {"session_id": "demo-1", "message": "My order ORD000266 was very late."}),
        ("POST", "/ask", {"session_id": "demo-1", "message": "Will I get any compensation for it?"}),
        ("POST", "/ask", {"session_id": "demo-2", "message": "Where is ORD00026?"}),
        ("POST", "/ask", {"message": "How long does a card refund take?"}),
    ]


if __name__ == "__main__":
    with httpx.Client(timeout=60) as client:
        for method, path, body in requests_to_send():
            response, ms = call(client, method, path, body)
            print(as_markdown(method, path, body, response, ms))
