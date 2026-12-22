# Agent Report

All results below come from `python -m src.agent` (code in `src/tools.py`, `src/memory.py`, `src/agent.py`).

## 1. Tools (`src/tools.py`)

| Tool | Returns | Error case |
|---|---|---|
| `get_order_details(order_id)` | order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr, membership_level | `{"error": ...}` if the ID is not `ORD` + exactly 6 digits, or not in `orders_clean.csv` |
| `check_delay_compensation(order_id)` | order_id, delay_min, compensation_inr, policy_id (`P01`) | same error dict |
| `predict_refund_risk(order_id)` | order_id, risk_probability, threshold (0.2), is_risky | same error dict |
| `search_policy(query)` | query, results (top 3: id, text, score) | `{"error": "empty query"}` |

P01 is applied as: delay >= 60 min -> INR 100; delay >= 30 min -> INR 50; otherwise INR 0. No tool raises on bad input.

## 2. Agent loop and rule table (`src/agent.py`)

- **Perceive:** raw text, every `ORD...` token found by regex, and the ticket class from `classify_ticket` (Part C MLP).
- **Reason:** validate first, then pick exactly one rule from the table below (checked top to bottom). The reason is stored as the `thought` string.
- **Act:** call the chosen tools. Each call adds a trace entry `{thought, action, action_input, observation}`.
- **Observe:** tool results become the Context chunks for `build_prompt`, and `mock_llm` writes the answer. The prompt's History section always holds the key facts, the buffer view and the recalled turns. Refusals are fixed polite sentences. The last trace entry is `final_answer`.

| Rule | Condition | Tools called | Context for the answer |
|---|---|---|---|
| R0 | Message is empty or only whitespace | none | polite refusal |
| R1 | An `ORD...` token that is not ORD + 6 digits | none | polite refusal |
| R2 | A well-formed order ID in the message (any class) | `get_order_details`; if it returns an error, stop and refuse; otherwise `check_delay_compensation` + `predict_refund_risk` | tool results, tagged `[P01]` |
| R3 | No ID, message mentions late/delay/compensation/credit, and memory holds `last_order_id` | same as R2, with the remembered ID | tool results, tagged `[P01]` |
| R4 | Memory question ("remind me", "what did I ask", "my name", "which order", "earlier") | none (reads memory) | key facts, or the top recalled turn if the question asks what was said earlier, tagged `[MEMORY]` |
| R5 | Greeting / self-introduction with no question mark | none | greeting with the remembered name, `[MEMORY]` |
| R6 | Anything else: a policy question (the class label only matters here, for the Thought) | `search_policy` | top-3 chunks; if the top score < `MIN_SCORE` (0.2) -> "No policy found for this question." |

## 3. Memory (`src/memory.py`)

- **Conversation buffer:** `memory.buffer`, a list of `{"role": "user" or "AI", "text": ...}` holding every turn.
- **Key facts:** `memory.facts`, updated every user turn: `name` ("I am X" / "My name is X"), `city` ("from X"), `last_order_id` (last `ORD` + 6 digits). All reads use `.get()` with a default.
- **Vector memory:** each user turn is embedded with all-MiniLM-L6-v2 (the same model as Parts C and D) and stored with its turn number. `recall(query, k=2)` returns the 2 most similar past turns by cosine similarity (the current turn is excluded).
- **Context-window guard:** `MAX_CONTEXT_TOKENS = 150` (tokens = whitespace-separated words). `history_for_prompt()` returns only the newest turns that fit. Older turns are hidden from this view, but never deleted from the buffer, vector memory or key facts.

## 4. Scripted 12-turn session (one session)

"Buffer" = tokens in the buffer view sent with this turn's prompt (always <= 150). "Dropped" = older turns left out of that view.

| # | User | Answer | Tools called | Buffer | Dropped | Recalled turns (similarity) |
|---|---|---|---|---|---|---|
| 1 | Hi, I am Aarav from Pune. | Hello Aarav, welcome to Swiggy Care. How can I help you with your order today? [MEMORY] | none | 6 | no | - |
| 2 | My order ORD000266 was very late. | Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 you get INR 100 wallet credit. [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 28 | no | 1 (0.1524) |
| 3 | Will I get any compensation for it? | Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 you get INR 100 wallet credit. [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 62 | no | 2 (0.1132), 1 (0.0451) |
| 4 | Also what is the refund timeline for UPI? | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02] | search_policy | 97 | no | 2 (0.2707), 3 (0.2178) |
| 5 | Can I use two promo codes next time? | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. [P08] | search_policy | 136 | no | 2 (0.2399), 3 (0.1533) |
| 6 | How do I change my registered mobile number? | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | search_policy | 141 | yes | 5 (0.2203), 2 (0.1347) |
| 7 | Do Gold members get free delivery? | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | 148 | yes | 2 (0.1921), 3 (0.1879) |
| 8 | The app freezes on the cart page. | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy | 145 | yes | 2 (0.1882), 7 (0.1296) |
| 9 | What is the cancellation fee after the restaurant accepts? | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. [P07] | search_policy | 149 | yes | 4 (0.3241), 7 (0.3065) |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. [P06] | search_policy | 131 | yes | 7 (0.4200), 9 (0.2303) |
| 11 | Remind me which order I complained about and what is my name? | You complained about order ORD000266. Your name is Aarav and you are from Pune. [MEMORY] | none (key facts) | 126 | yes | 2 (0.4922), 3 (0.1880) |
| 12 | What did I ask earlier about changing my number? | In turn 6 you asked: "How do I change my registered mobile number?" (recalled from vector memory, similarity 0.56). [MEMORY] | none (vector recall) | 150 | yes | 6 (0.5552), 11 (0.3059) |

Final key facts: `{'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}`.

**Which memory component answered the three memory turns:**

- **Turn 3** has no order ID. Rule R3 took `ORD000266` from **key facts** (`last_order_id`, stored at turn 2) and called the tools again: delay 104 minutes, INR 100.
- **Turn 11** was answered from **key facts** (`last_order_id` = ORD000266, `name` = Aarav). Turns 1 and 2 had already been dropped from the buffer view (dropped since turn 6), so the buffer alone could not have answered it.
- **Turn 12** was answered by **vector memory**: `recall` returned turn 6 with similarity 0.5552, ahead of turn 11 (0.3059).

## 5. Scenario evaluation (fresh session each)

| # | Message | Tools called | Delay / INR | Expected | Match |
|---|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | 104 / 100 (P01) | delay 104, INR 100, P01 | yes |
| 2 | Order ORD000047 arrived late | same three | 58 / 50 (P01) | delay 58, INR 50, P01 | yes |
| 3 | ORD000009 reached after a long wait | same three | 30 / 50 (P01) | delay 30, INR 50, P01 (boundary) | yes |
| 4 | ORD000001 was a bit late | same three | 29 / 0 | delay 29, INR 0 (boundary) | yes |
| 5 | ORD000002 was fine, just checking the status | same three | 8 / 0 | delay 8, INR 0 | yes |
| 6 | ORD999999 never reached me | get_order_details only (returned `order ORD999999 not found`) | - | only get_order_details, then a polite refusal | yes |
| 7 | Where is ORD00026? | none | - | malformed ID rejected, no tool | yes |
| 8 | How long does a card refund take? | search_policy | - (answer cites [P02]) | search_policy, P02 cited | yes |

8/8 scenarios match.

## 6. Invalid input: three polite refusals

| Input | Tools called | Answer |
|---|---|---|
| `Where is ORD00026?` (malformed) | none | Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by exactly six digits, for example ORD000266. Please check it and send it again. |
| `""` and `"   "` (empty / whitespace) | none | Sorry, I did not receive a message. Please type your question, and include your order ID (for example ORD000266) if it is about an order. |
| `ORD999999 never reached me` (not found) | get_order_details (once) | Sorry, I could not find order ORD999999. Please check the order ID and try again, and I will be happy to help. |

Example trace entry (scenario "ORD000266 was late"):

```
{'thought': 'Well-formed order ID ORD000266 (class late_delivery): look the order up, then check P01 compensation and refund risk.',
 'action': 'get_order_details', 'action_input': 'ORD000266',
 'observation': {'order_id': 'ORD000266', 'city': 'Bengaluru', 'payment_mode': 'UPI', 'promised_eta_min': 30,
                 'actual_delivery_min': 134, 'delay_min': 104, 'order_value_inr': 406, 'membership_level': 'Gold'}}
```

## 7. Single agent or several

We built one agent because the job is small: four cheap tools, one customer at a time, and a fixed rule table that chooses the tools.
One agent keeps the memory, the trace and the validation in one place, so every decision is easy to test and debug.
Splitting it would add hand-offs, extra latency and more places for context to be lost, with no gain at this size.
We would split it when the tools grow (for example refunds that move money, live rider tracking, escalation to humans), or when different steps need different permissions or models.
In that case we would use three agents:
1. A **Router agent** that validates the message, classifies it and reads memory. It hands on `{text, category, order_id, key_facts}`.
2. An **Order agent** that calls the order, compensation and risk tools. It hands on the tool results and their policy IDs.
3. A **Policy agent** that runs retrieval and writes the grounded answer from the tool results and policy chunks, then returns the answer and the trace to the Router, which stores it in memory.
