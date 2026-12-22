"""Part E - the care agent loop: Perceive -> Reason -> Act -> Observe.

Rule table (also in docs/agent_report.md), checked top to bottom:

  R0  empty / whitespace message           -> refuse, no tool
  R1  an ORD... token that is not ORD+6    -> refuse, no tool
  R2  well-formed order ID in the message  -> get_order_details; if error ->
      (any class)                             refuse; else check_delay_compensation
                                              + predict_refund_risk
  R3  no ID, lateness/compensation words,  -> same as R2 with the remembered
      and a remembered last_order_id          last_order_id
  R4  memory question ("remind me", "what  -> no tool; key facts (or the recalled
      did I ask", "my name", "earlier")       turn) is the first Context chunk [MEMORY]
  R5  greeting / self-introduction         -> no tool; greet by remembered name
  R6  anything else (policy question; the  -> search_policy; top score < MIN_SCORE
      class label only picks this path)       -> "No policy found for this question."
"""

import re

from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (
    ORDER_ID_RE,
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

ORDER_TOKEN_RE = re.compile(r"\bORD\d*\b")  # anything that looks like an order ID
LATENESS_RE = re.compile(r"\b(late|delay\w*|compensat\w*|credit)\b", re.I)
MEMORY_RE = re.compile(r"\b(remind me|what did i ask|my name|which order|earlier)\b", re.I)
RECALL_RE = re.compile(r"\b(what did i ask|earlier|before)\b", re.I)
GREETING_RE = re.compile(r"^\s*(hi|hello|hey)\b|\b(I am|my name is)\s+[A-Z]", re.I)

TOOLS = {
    "get_order_details": get_order_details,
    "check_delay_compensation": check_delay_compensation,
    "predict_refund_risk": predict_refund_risk,
    "search_policy": search_policy,
}

EMPTY_REPLY = ("Sorry, I did not receive a message. Please type your question, and "
               "include your order ID (for example ORD000266) if it is about an order.")
MALFORMED_REPLY = ("Sorry, {oid} is not a valid order ID. Order IDs are ORD followed by "
                   "exactly six digits, for example ORD000266. Please check it and send it again.")
NOT_FOUND_REPLY = ("Sorry, I could not find order {oid}. Please check the order ID "
                   "and try again, and I will be happy to help.")


# ---------- Perceive ----------
def perceive(message):
    """Raw text, order-ID tokens found by regex, and the ticket category."""
    text = message if isinstance(message, str) else ""
    tokens = ORDER_TOKEN_RE.findall(text)
    category, confidence = classify_ticket(text) if text.strip() else (None, 0.0)
    return {"text": text, "order_tokens": tokens, "category": category,
            "confidence": round(confidence, 4)}


# ---------- Reason ----------
def reason(inp, memory):
    """Pick a rule from the table. Returns (rule, thought, order_id)."""
    text, tokens = inp["text"], inp["order_tokens"]
    if not text.strip():
        return "R0", "Message is empty, so refuse without calling any tool.", None
    bad = [t for t in tokens if not ORDER_ID_RE.match(t)]
    if bad:
        return "R1", f"{bad[0]} is not ORD + six digits, so refuse without calling any tool.", bad[0]
    if tokens:
        oid = tokens[-1]
        return ("R2", f"Well-formed order ID {oid} (class {inp['category']}): look the order "
                      "up, then check P01 compensation and refund risk.", oid)
    remembered = memory.get_fact("last_order_id")
    if remembered and LATENESS_RE.search(text):
        return ("R3", f"No ID in the message, but it is about lateness/compensation and memory "
                      f"holds {remembered}: use that order.", remembered)
    if MEMORY_RE.search(text):
        how = "vector recall" if RECALL_RE.search(text) else "key facts"
        return "R4", f"Memory question: answer from {how}, no tool needed.", None
    if GREETING_RE.search(text) and "?" not in text:
        return "R5", "Greeting / introduction: no tool needed, greet the customer.", None
    return ("R6", f"Policy question (class {inp['category']}): search the policy handbook.",
            None)


def order_chunk(details, comp, risk):
    """Tool results as Context text; the first two sentences are the answer."""
    if comp["compensation_inr"]:
        outcome = f"you get INR {comp['compensation_inr']} wallet credit"
    else:
        outcome = "no compensation is due (INR 0) because the delay is under 30 minutes"
    return (f"Order {details['order_id']} was promised in {details['promised_eta_min']} minutes "
            f"and delivered in {details['actual_delivery_min']} minutes, a delay of "
            f"{comp['delay_min']} minutes. Under policy {comp['policy_id']} {outcome}. "
            f"Refund risk is {risk['risk_probability']:.2f}"
            f" ({'high' if risk['is_risky'] else 'low'}).")


def build_history(memory, recalled):
    """Key facts + buffer view + recalled turns, all of which go in the prompt."""
    lines = [f"Key facts: {memory.facts_text()}", "Recent turns:", memory.history_for_prompt()]
    if recalled:
        lines.append("Recalled turns: " + "; ".join(
            f"turn {r['turn']} ({r['score']:.2f}): {r['text']}" for r in recalled))
    return "\n".join(lines)


# ---------- the loop ----------
def run_agent(message, session=None):
    """Answer one customer message. session is a Memory (a new one if None).

    Returns {"answer", "trace", "tools_called", "rule", "category", "buffer_tokens",
    "dropped", "recalled"}; every trace entry has thought, action, action_input
    and observation.
    """
    memory = session if session is not None else Memory()
    trace = []

    def act(thought, name, arg):
        result = TOOLS[name](arg)
        trace.append({"thought": thought, "action": name, "action_input": arg,
                      "observation": result})
        return result

    # Perceive
    inp = perceive(message)
    turn = memory.add_user(inp["text"]) if inp["text"].strip() else None
    recalled = memory.recall(inp["text"], k=2, exclude_turn=turn) if turn else []

    # Reason
    rule, thought, oid = reason(inp, memory)

    # Act + Observe
    chunks, reply = [], None
    if rule == "R0":
        reply = EMPTY_REPLY
    elif rule == "R1":
        reply = MALFORMED_REPLY.format(oid=oid)
    elif rule in ("R2", "R3"):
        details = act(thought, "get_order_details", oid)
        if "error" in details:
            reply = NOT_FOUND_REPLY.format(oid=oid)
        else:
            comp = act("Order found: apply policy P01 to its delay.",
                       "check_delay_compensation", oid)
            risk = act("Score the order's refund risk with model v2.",
                       "predict_refund_risk", oid)
            chunks = [{"id": comp["policy_id"], "text": order_chunk(details, comp, risk)}]
    elif rule == "R4":
        if RECALL_RE.search(inp["text"]) and recalled:
            top = recalled[0]
            text = (f'In turn {top["turn"]} you asked: "{top["text"]}" '
                    f'(recalled from vector memory, similarity {top["score"]:.2f}).')
            source = "vector memory"
        else:
            text = (f"You complained about order {memory.get_fact('last_order_id', 'none')}. "
                    f"Your name is {memory.get_fact('name', 'not known')} and you are from "
                    f"{memory.get_fact('city', 'an unknown city')}.")
            source = "key facts"
        trace.append({"thought": thought, "action": f"read_memory ({source})",
                      "action_input": inp["text"], "observation": text})
        chunks = [{"id": "MEMORY", "text": text}]
    elif rule == "R5":
        name = memory.get_fact("name", "there")
        chunks = [{"id": "MEMORY", "text": f"Hello {name}, welcome to Swiggy Care. "
                                           "How can I help you with your order today?"}]
    else:  # R6
        found = act(thought, "search_policy", inp["text"])
        results = found.get("results", [])
        if results and results[0]["score"] >= MIN_SCORE:
            chunks = [{"id": r["id"], "text": r["text"]} for r in results]

    if reply is None:  # every non-refusal answer goes through the prompt + mock LLM
        prompt = build_prompt(inp["text"], chunks, build_history(memory, recalled))
        reply = mock_llm(prompt)
    if not trace:
        trace.append({"thought": thought, "action": "none", "action_input": None,
                      "observation": None})
    trace.append({"thought": "Write the final answer.", "action": "final_answer",
                  "action_input": rule, "observation": reply})

    _, tokens, dropped = memory.buffer_view()
    if turn:
        memory.add_ai(reply)
    return {
        "answer": reply,
        "trace": trace,
        "tools_called": [t["action"] for t in trace if t["action"] in TOOLS],
        "rule": rule,
        "category": inp["category"],
        "buffer_tokens": tokens,
        "dropped": dropped,
        "recalled": recalled,
    }


SESSION = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", "delay 104, INR 100, P01"),
    ("Order ORD000047 arrived late", "delay 58, INR 50, P01"),
    ("ORD000009 reached after a long wait", "delay 30, INR 50, P01"),
    ("ORD000001 was a bit late", "delay 29, INR 0"),
    ("ORD000002 was fine, just checking the status", "delay 8, INR 0"),
    ("ORD999999 never reached me", "only get_order_details, polite refusal"),
    ("Where is ORD00026?", "malformed, no tool"),
    ("How long does a card refund take?", "search_policy, P02"),
]


if __name__ == "__main__":
    memory = Memory()
    for i, msg in enumerate(SESSION, 1):
        out = run_agent(msg, memory)
        recalled = ", ".join(f"turn {r['turn']} ({r['score']:.4f})" for r in out["recalled"])
        print(f"{i:>2} | {msg}\n   -> {out['answer']}\n   rule {out['rule']} | "
              f"tools {out['tools_called']} | buffer {out['buffer_tokens']} tokens | "
              f"dropped {out['dropped']} | recalled {recalled or '-'}")
    print("facts:", memory.facts)
    print("=" * 60)
    for i, (msg, expected) in enumerate(SCENARIOS, 1):
        out = run_agent(msg)
        comp = next((t["observation"] for t in out["trace"]
                     if t["action"] == "check_delay_compensation"), {})
        print(f"{i} | {msg} | tools {out['tools_called']} | delay {comp.get('delay_min')} "
              f"INR {comp.get('compensation_inr')} | expected {expected}\n   -> {out['answer']}")
    print("=" * 60)
    for msg in ["", "   "]:
        out = run_agent(msg)
        print(repr(msg), out["tools_called"], out["answer"])
    print(run_agent("ORD000266 was late")["trace"][0])
