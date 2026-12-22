"""Part D - prompt builder, deterministic mock LLM and grounded answer()."""

import re

from src.rag import OUT_OF_SCOPE, QUESTIONS, retrieve

SYSTEM_PROMPT_PATH = "prompts/system_prompt.md"
NO_POLICY = "No policy found for this question."
INSUFFICIENT = "INSUFFICIENT: no policy matched this question."
MAX_WORDS = 80

# In-scope top-1 scores are 0.2763 or higher; out-of-scope ones are 0.1381 or
# lower (see section 6 of docs/rag_report.md). 0.2 sits in the gap.
MIN_SCORE = 0.2


def read_system_prompt(path=SYSTEM_PROMPT_PATH):
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def format_context(chunks):
    """Each chunk on its own line, prefixed with its source tag, e.g. [P05]."""
    if not chunks:
        return INSUFFICIENT
    return "\n".join(f"[{c['id']}] {c['text']}" for c in chunks)


def build_prompt(query, chunks, history=""):
    """One prompt string: Goal, Context, Constraint, Format, Example (+ History, Question).

    chunks: list of {"id": "P05" or "MEMORY", "text": ...}; an empty list marks
    the context as insufficient.
    """
    static = read_system_prompt()
    goal, rest = static.split("## Constraint", 1)
    parts = [
        goal.strip(),
        "## Context\n" + format_context(chunks),
        "## Constraint" + rest.rstrip(),
        "## History\n" + (history.strip() or "(none)"),
        "## Question\n" + query,
    ]
    return "\n\n".join(parts) + "\n"


def mock_llm(prompt):
    """Deterministic stand-in for an LLM. No network calls.

    Reads the Context section, answers from the first chunk only, and ends with
    that chunk's tag, e.g. [P05] or [MEMORY].
    """
    context = re.search(r"## Context\n(.*?)\n## ", prompt, flags=re.DOTALL).group(1).strip()
    if context.startswith("INSUFFICIENT"):
        return NO_POLICY
    first = context.split("\n[")[0]                      # first chunk only
    tag, body = re.match(r"\[(\w+)\]\s*(.*)", first, flags=re.DOTALL).groups()
    body = re.sub(r"^## P\d{2} - [^\n]*\n", "", body)    # drop the policy heading
    body = " ".join(body.split())                         # join wrapped lines
    sentences = re.split(r"(?<=\.)\s+", body)
    answer = " ".join(sentences[:2])
    words = answer.split()
    if len(words) > MAX_WORDS - 2:
        answer = " ".join(words[:MAX_WORDS - 2]) + "..."
    return f"{answer} [{tag}]"


def answer(query, history="", k=3):
    """Retrieve, check the top score against MIN_SCORE, build the prompt, call mock_llm."""
    chunks = retrieve(query, k=k)
    if not chunks or chunks[0]["score"] < MIN_SCORE:
        chunks = []
    return mock_llm(build_prompt(query, chunks, history))


if __name__ == "__main__":
    print(build_prompt(QUESTIONS[4][0], retrieve(QUESTIONS[4][0])))
    print("=" * 60)
    correct = refused = wrongly_refused = 0
    for q, expected in QUESTIONS + [(q, None) for q in OUT_OF_SCOPE]:
        top = retrieve(q, k=1)[0]
        reply = answer(q)
        if expected is None:
            refused += reply == NO_POLICY
        else:
            correct += reply.endswith(f"[{expected}]")
            wrongly_refused += reply == NO_POLICY
        print(f"{top['score']:.4f} | {top['id']} | {expected} | {q} -> {reply}")
    print(f"MIN_SCORE={MIN_SCORE}: correct policy {correct}/12, "
          f"wrongly refused {wrongly_refused}/12, out-of-scope refused {refused}/3")
