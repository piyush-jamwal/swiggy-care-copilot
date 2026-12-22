"""Part D - policy chunking, embeddings, retrieval and evaluation."""

import json
import math
import re

import numpy as np
import pandas as pd

from src.text import STOP_WORDS, clean_text, encode

POLICIES_PATH = "data/raw/policies.md"
STORE_PATH = "data/processed/policy_store.jsonl"
CHUNK_SIZE = 200

# The 12 labelled in-scope questions from the brief, with the correct policy.
QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


def read_policies(path=POLICIES_PATH):
    """The whole handbook as one string."""
    with open(path, encoding="utf-8") as f:
        return f.read()


# ---------- 1. Chunking ----------


def section_chunks(text):
    """One chunk per policy section (## P01 ... ## P12), keeping the policy ID.

    Each chunk also records its start/end position in the handbook.
    """
    heads = list(re.finditer(r"^## (P\d{2}) - .*$", text, flags=re.MULTILINE))
    chunks = []
    for i, head in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        chunks.append(
            {
                "id": head.group(1),
                "text": text[head.start() : end].strip(),
                "start": head.start(),
                "end": end,
            }
        )
    return chunks


def fixed_chunks(text, size=CHUNK_SIZE):
    """Cut the whole handbook into consecutive pieces of `size` characters."""
    return [
        {
            "id": f"F{i // size:02d}",
            "text": text[i : i + size],
            "start": i,
            "end": min(i + size, len(text)),
        }
        for i in range(0, len(text), size)
    ]


# ---------- 2. Cosine similarity ----------


def cosine_sim(a, b):
    """cos(a, b) = (a . b) / (|a| * |b|)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    dot = np.sum(a * b)  # sum of element-wise products
    norm_a = math.sqrt(np.sum(a * a))  # magnitude of a
    norm_b = math.sqrt(np.sum(b * b))
    return dot / (norm_a * norm_b)


def check_cosine(vectors, n_pairs=20, seed=42):
    """Compare cosine_sim with sklearn on random pairs; return the largest difference."""
    from sklearn.metrics.pairwise import cosine_similarity

    rng = np.random.default_rng(seed)
    pairs = rng.integers(0, len(vectors), size=(n_pairs, 2))
    diffs = [
        abs(
            cosine_sim(vectors[i], vectors[j])
            - cosine_similarity(vectors[[i]], vectors[[j]])[0, 0]
        )
        for i, j in pairs
    ]
    largest = max(diffs)
    assert largest < 1e-6, largest
    return largest


# ---------- 3. Store and retrieve ----------


def build_store(chunks):
    """Add each chunk's 384-number vector."""
    vectors = encode([c["text"] for c in chunks])
    return [{**c, "vector": v.tolist()} for c, v in zip(chunks, vectors)]


def save_store(store, path=STORE_PATH):
    """One JSON object per line: id, text, start, end, vector."""
    with open(path, "w", encoding="utf-8") as f:
        for entry in store:
            f.write(json.dumps(entry) + "\n")


def load_store(path=STORE_PATH):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


_default_store = None


def retrieve(query, k=3, store=None):
    """Top-k chunks by cosine similarity to the query, highest score first."""
    global _default_store
    if store is None:
        if _default_store is None:
            _default_store = load_store()
        store = _default_store
    q = encode([query])[0]
    scored = [
        {"id": c["id"], "text": c["text"], "score": float(cosine_sim(q, c["vector"]))}
        for c in store
    ]
    return sorted(scored, key=lambda c: c["score"], reverse=True)[:k]


def keyword_retrieve(query, k=3, store=None):
    """Baseline: score = number of query words (no stop words) found in the chunk.

    Chunks with no matching word are not returned, so a query may get fewer than k.
    """
    store = store if store is not None else load_store()
    words = {w for w in clean_text(query) if w not in STOP_WORDS}
    scored = [
        {
            "id": c["id"],
            "text": c["text"],
            "score": len(words & set(clean_text(c["text"]))),
        }
        for c in store
    ]
    scored = [c for c in scored if c["score"] > 0]
    return sorted(scored, key=lambda c: c["score"], reverse=True)[:k]


# ---------- 4. Evaluation ----------


def policies_hit(chunk_id, store_by_id, sections):
    """Policy IDs whose section text overlaps this chunk."""
    c = store_by_id[chunk_id]
    return {
        s["id"] for s in sections if c["start"] < s["end"] and s["start"] < c["end"]
    }


def evaluate(store, sections, method=retrieve):
    """hit@1, hit@3 and the top-1 result for each labelled question."""
    by_id = {c["id"]: c for c in store}
    rows = []
    for question, answer in QUESTIONS:
        top = method(question, k=3, store=store)
        hits = [answer in policies_hit(c["id"], by_id, sections) for c in top]
        rows.append(
            {
                "question": question,
                "correct": answer,
                "top1": top[0]["id"] if top else "none",
                "top1_score": round(top[0]["score"], 4) if top else 0,
                "hit@1": bool(hits) and hits[0],
                "hit@3": any(hits),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 80)
    text = read_policies()
    sections = section_chunks(text)
    fixed = fixed_chunks(text)
    print("section chunks:", len(sections), [c["id"] for c in sections])
    print("fixed chunks:", len(fixed), "handbook characters:", len(text))
    for c in fixed[1:4]:
        print(c["id"], repr(c["text"]))

    section_store = build_store(sections)
    fixed_store = build_store(fixed)
    print(
        "vector columns:",
        len(section_store[0]["vector"]),
        len(fixed_store[0]["vector"]),
    )
    all_vectors = np.array([c["vector"] for c in section_store + fixed_store])
    print("largest |cosine_sim - sklearn|:", check_cosine(all_vectors))

    save_store(section_store)
    print("saved", STORE_PATH)

    results = {
        "section": evaluate(section_store, sections),
        "fixed_200": evaluate(fixed_store, sections),
        "keyword": evaluate(section_store, sections, method=keyword_retrieve),
    }
    for name, r in results.items():
        print(f"{name}: hit@1 {r['hit@1'].sum()}/12, hit@3 {r['hit@3'].sum()}/12")
    table = pd.DataFrame(
        {
            "question": results["section"]["question"],
            "correct": results["section"]["correct"],
        }
    )
    for name, r in results.items():
        table[name] = r["top1"] + " (" + r["top1_score"].astype(str) + ")"
        table[name + "_hit3"] = r["hit@3"]
    print(table.to_string())
