# API Log

## 1. Starting the server

```bash
source .venv/bin/activate
uvicorn app:app --host 127.0.0.1 --port 8000
```

At start-up the app loads the v2 risk model, the sentence encoder and the ticket MLP once (`lifespan` in `app.py`), so no request pays the loading cost.
The requests below were sent to that running server by `python -m src.api_requests` (httpx).
Each heading shows the HTTP status, the round-trip time measured by the client, and the server's own time from the `X-Process-Time-ms` response header.
Invalid payloads are rejected by the pydantic classes with HTTP 422 and a list of what is wrong. The server does not crash.

## 2. Request and response pairs

**GET /health**: HTTP 200, 2.8 ms (server 0.5 ms)

Response:
```json
{
  "status": "ok",
  "model_version": "v2"
}
```

**POST /predict-risk**: HTTP 200, 12.9 ms (server 12.0 ms)

Request:
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```
Response:
```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.6946352124214172,
  "threshold": 0.2,
  "is_risky": true,
  "model_version": "v2"
}
```

**POST /predict-risk**: HTTP 200, 8.7 ms (server 7.8 ms)

Request:
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```
Response:
```json
{
  "order_id": "ORD001627",
  "risk_probability": 0.2427477240562439,
  "threshold": 0.2,
  "is_risky": true,
  "model_version": "v2"
}
```

**POST /predict-risk**: HTTP 200, 8.1 ms (server 7.1 ms)

Request:
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```
Response:
```json
{
  "order_id": "ORD000002",
  "risk_probability": 0.080983467400074,
  "threshold": 0.2,
  "is_risky": false,
  "model_version": "v2"
}
```

**POST /predict-risk**: HTTP 422, 1.3 ms (server 0.5 ms)

Request:
```json
{
  "order_id": "ORD000266",
  "order_date": "2026-05-08",
  "order_hour": 27,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "Bitcoin",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```
Response:
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_id"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "order_date": "2026-05-08",
        "order_hour": 27,
        "city": "Bengaluru",
        "city_tier": "Metro",
        "cuisine_category": "North Indian",
        "membership_level": "Gold",
        "payment_mode": "Bitcoin",
        "weather": "Clear",
        "items_count": 2,
        "order_value_inr": 406,
        "delivery_distance_km": 2.5,
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "restaurant_rating": 3.7,
        "customer_age": 35.0,
        "customer_tenure_days": 899,
        "orders_last_90d": 15,
        "avg_order_value_inr": 338,
        "is_high_value_order": false
      }
    },
    {
      "type": "less_than_equal",
      "loc": [
        "body",
        "order_hour"
      ],
      "msg": "Input should be less than or equal to 23",
      "input": 27,
      "ctx": {
        "le": 23
      }
    },
    {
      "type": "literal_error",
      "loc": [
        "body",
        "payment_mode"
      ],
      "msg": "Input should be 'UPI', 'Card', 'Cash on Delivery' or 'Wallet'",
      "input": "Bitcoin",
      "ctx": {
        "expected": "'UPI', 'Card', 'Cash on Delivery' or 'Wallet'"
      }
    }
  ]
}
```

**POST /triage**: HTTP 200, 8.5 ms (server 7.6 ms)

Request:
```json
{
  "text": "My biryani came 70 minutes late and it was cold"
}
```
Response:
```json
{
  "category": "food_quality",
  "confidence": 0.7127
}
```

**POST /triage**: HTTP 200, 8.0 ms (server 7.0 ms)

Request:
```json
{
  "text": "Money got deducted but the order failed"
}
```
Response:
```json
{
  "category": "payment_failure",
  "confidence": 0.9455
}
```

**POST /triage**: HTTP 200, 8.6 ms (server 7.8 ms)

Request:
```json
{
  "text": "They forgot to include the raita in my order"
}
```
Response:
```json
{
  "category": "wrong_or_missing_item",
  "confidence": 0.9514
}
```

**POST /triage**: HTTP 422, 1.4 ms (server 0.6 ms)

Request:
```json
{
  "text": "   "
}
```
Response:
```json
{
  "detail": [
    {
      "type": "string_pattern_mismatch",
      "loc": [
        "body",
        "text"
      ],
      "msg": "String should match pattern '\\S'",
      "input": "   ",
      "ctx": {
        "pattern": "\\S"
      }
    }
  ]
}
```

**POST /ask**: HTTP 200, 19.0 ms (server 18.0 ms)

Request:
```json
{
  "session_id": "demo-1",
  "message": "Hi, I am Aarav from Pune."
}
```
Response:
```json
{
  "session_id": "demo-1",
  "answer": "Hello Aarav, welcome to Swiggy Care. How can I help you with your order today? [MEMORY]",
  "trace": [
    {
      "thought": "Greeting / introduction: no tool needed, greet the customer.",
      "action": "none",
      "action_input": null,
      "observation": null
    },
    {
      "thought": "Write the final answer.",
      "action": "final_answer",
      "action_input": "R5",
      "observation": "Hello Aarav, welcome to Swiggy Care. How can I help you with your order today? [MEMORY]"
    }
  ],
  "tools_called": []
}
```

**POST /ask**: HTTP 200, 29.1 ms (server 28.1 ms)

Request:
```json
{
  "session_id": "demo-1",
  "message": "My order ORD000266 was very late."
}
```
Response:
```json
{
  "session_id": "demo-1",
  "answer": "Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 you get INR 100 wallet credit. [P01]",
  "trace": [
    {
      "thought": "Well-formed order ID ORD000266 (class late_delivery): look the order up, then check P01 compensation and refund risk.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order found: apply policy P01 to its delay.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Score the order's refund risk with model v2.",
      "action": "predict_refund_risk",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.6946,
        "threshold": 0.2,
        "is_risky": true
      }
    },
    {
      "thought": "Write the final answer.",
      "action": "final_answer",
      "action_input": "R2",
      "observation": "Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 you get INR 100 wallet credit. [P01]"
    }
  ],
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ]
}
```

**POST /ask**: HTTP 200, 26.2 ms (server 25.1 ms)

Request:
```json
{
  "session_id": "demo-1",
  "message": "Will I get any compensation for it?"
}
```
Response:
```json
{
  "session_id": "demo-1",
  "answer": "Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 you get INR 100 wallet credit. [P01]",
  "trace": [
    {
      "thought": "No ID in the message, but it is about lateness/compensation and memory holds ORD000266: use that order.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order found: apply policy P01 to its delay.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Score the order's refund risk with model v2.",
      "action": "predict_refund_risk",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.6946,
        "threshold": 0.2,
        "is_risky": true
      }
    },
    {
      "thought": "Write the final answer.",
      "action": "final_answer",
      "action_input": "R3",
      "observation": "Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 you get INR 100 wallet credit. [P01]"
    }
  ],
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ]
}
```

**POST /ask**: HTTP 200, 18.5 ms (server 17.5 ms)

Request:
```json
{
  "session_id": "demo-2",
  "message": "Where is ORD00026?"
}
```
Response:
```json
{
  "session_id": "demo-2",
  "answer": "Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by exactly six digits, for example ORD000266. Please check it and send it again.",
  "trace": [
    {
      "thought": "ORD00026 is not ORD + six digits, so refuse without calling any tool.",
      "action": "none",
      "action_input": null,
      "observation": null
    },
    {
      "thought": "Write the final answer.",
      "action": "final_answer",
      "action_input": "R1",
      "observation": "Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by exactly six digits, for example ORD000266. Please check it and send it again."
    }
  ],
  "tools_called": []
}
```

**POST /ask**: HTTP 422, 1.2 ms (server 0.4 ms)

Request:
```json
{
  "message": "How long does a card refund take?"
}
```
Response:
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "Field required",
      "input": {
        "message": "How long does a card refund take?"
      }
    }
  ]
}
```

Notes:
- The `/ask` calls in session `demo-1` share one `Memory`. The third message has no order ID, but the agent used the remembered ORD000266 (delay 104 minutes, INR 100).
- The last `/ask` call has no `session_id`, so it is rejected with 422. An empty `message` is not a payload error: the agent answers it with a polite refusal and calls no tool.
- `/triage` sent the first ticket to `food_quality` ("late" *and* "cold"). The ticket mixes two categories, and the classifier picks one.

## 3. Batch versus real-time prediction

From `python -m src.predict` (model v2, already loaded in memory, same machine as above):

| Mode | Call | Total time | Orders | Time per order |
|---|---|---|---|---|
| Real-time | `predict_one(order_dict)`, average of 100 calls | 6.55 ms per call | 1 | 6.55 ms |
| Batch | `predict_batch("data/processed/orders_clean.csv", "data/processed/predictions.csv")`, one call | 18.7 ms | 4,000 | 0.0047 ms |

- Per order, batch is about 1,400 times faster: the feature building and `predict_proba` run once over the whole table, not 4,000 times over one row.
- **Agreement:** over 20 random orders (seed 42), the largest |`predict_one` - in-memory `predict_batch`| is **0.0** (limit 1e-9). The written CSV also matches the in-memory values exactly (0.0, limit 1e-6).

**Which mode for which care use case:**
- **Batch:** the nightly list of yesterday's orders to check proactively, for example to send credits or call high-risk customers before they complain. Nobody is waiting, and 4,000 orders take under 20 ms. Retraining checks and monitoring reports also use batch.
- **Real-time:** a live chat message or `/ask` call about one order, and `/predict-risk` when an agent opens a ticket. The customer is waiting, so we need one answer now. About 7 ms per order is fast enough.
- Batch cannot answer an order placed after the last run, and real-time is wasteful for thousands of orders, so the project uses both.
