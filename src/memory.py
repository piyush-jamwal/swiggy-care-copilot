"""Part E - conversation buffer, key facts and vector memory."""

import re

from src.rag import cosine_sim
from src.text import encode

MAX_CONTEXT_TOKENS = 150  # tokens approximated as whitespace-separated words

NAME_RE = re.compile(r"\b(?:I am|I'm|My name is)\s+([A-Z][a-z]+)")
CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-z]+)")
ORDER_RE = re.compile(r"\bORD\d{6}\b")


def count_tokens(text):
    return len(text.split())


class Memory:
    """Three memories for one session.

    buffer  : every turn, as {"role": "user" or "AI", "text": ...}
    facts   : key facts - name, city, last_order_id (read with .get())
    vectors : each user turn embedded, as {"turn", "text", "vector"}
    """

    def __init__(self):
        self.buffer = []
        self.facts = {}
        self.vectors = []
        self.turn = 0

    def add_user(self, text):
        """Store a user turn in all three memories; returns its turn number."""
        self.turn += 1
        self.buffer.append({"role": "user", "text": text})
        self.update_facts(text)
        self.vectors.append({"turn": self.turn, "text": text, "vector": encode([text])[0]})
        return self.turn

    def add_ai(self, text):
        self.buffer.append({"role": "AI", "text": text})

    def update_facts(self, text):
        """Pick up the name, city and last order ID if this turn mentions them."""
        for key, pattern in [("name", NAME_RE), ("city", CITY_RE)]:
            match = pattern.search(text)
            if match:
                self.facts[key] = match.group(1)
        ids = ORDER_RE.findall(text)
        if ids:
            self.facts["last_order_id"] = ids[-1]

    def get_fact(self, key, default=None):
        return self.facts.get(key, default)

    def facts_text(self):
        return (f"name={self.facts.get('name', 'unknown')}, "
                f"city={self.facts.get('city', 'unknown')}, "
                f"last_order_id={self.facts.get('last_order_id', 'none')}")

    def recall(self, query, k=2, exclude_turn=None):
        """The k past user turns most similar to the query (cosine similarity)."""
        q = encode([query])[0]
        scored = [
            {"turn": v["turn"], "text": v["text"], "score": float(cosine_sim(q, v["vector"]))}
            for v in self.vectors
            if v["turn"] != exclude_turn
        ]
        return sorted(scored, key=lambda r: r["score"], reverse=True)[:k]

    def buffer_view(self):
        """Most recent turns whose total words fit in MAX_CONTEXT_TOKENS.

        Returns (turns, tokens, dropped). Older turns are only hidden here;
        they stay in self.buffer, self.vectors and self.facts.
        """
        view, tokens = [], 0
        for entry in reversed(self.buffer):
            n = count_tokens(entry["text"])
            if tokens + n > MAX_CONTEXT_TOKENS:
                break
            view.insert(0, entry)
            tokens += n
        return view, tokens, len(view) < len(self.buffer)

    def history_for_prompt(self):
        """The buffer view as text, one 'role: text' line per turn."""
        view, _, _ = self.buffer_view()
        return "\n".join(f"{e['role']}: {e['text']}" for e in view)
