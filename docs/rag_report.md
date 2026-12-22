# RAG Report

All numbers come from `python -m src.rag` and `python -m src.llm`, using `data/raw/policies.md` (2,976 characters, 12 policies).

## 1. Chunking

| Chunker | Chunks |
|---|---|
| Section chunker (one per `## P01` … `## P12`, keeps the policy ID) | **12** |
| Fixed-size chunker (200 characters) | **15** |

Three fixed-size chunks that start or end in the middle of a word or sentence:

| Chunk | Starts with | Ends with | What it does to meaning |
|---|---|---|---|
| F01 | " more after the promised ETA, the credit is 100 INR…" | "…go back to the original paym" | It starts mid-sentence, so "100 INR" has lost its condition ("60 minutes or"). It ends mid-word and mixes the end of P01 with the start of P02. |
| F02 | "ent method. Wallet refunds are instant…" | "…not when the order was pl" | "ent method" is half a word. The refund rule is cut before "placed", so the timeline rule is incomplete. |
| F03 | "aced. ## P03 - Missing or Wrong Items…" | "…or arrange a replacement delivery" | It starts with the stray end of P02 ("aced."), then switches to P03. The reader can't tell where one policy ends and the next begins. |

Fixed-size chunks ignore the handbook's structure. A rule and its condition can land in different chunks, and one chunk can mix two policies, so an answer built from it may be wrong or cite the wrong policy.

## 2. Embeddings and cosine similarity

Both chunk sets are embedded with `all-MiniLM-L6-v2`, using the same encoder as Part C (`src.text.encode`). The code asserts that both matrices have **384 columns**.

`cosine_sim(a, b)` is written by hand: the dot product divided by the product of the two magnitudes. `check_cosine` compares it with `sklearn.metrics.pairwise.cosine_similarity` on **20 random vector pairs** (`seed=42`) and asserts that every difference is below 1e-6.

**Largest absolute difference: 3.9e-16.**

## 3. Store and retrieve

The section store is saved to `data/processed/policy_store.jsonl`, a plain text file with one JSON object per line: `id`, `text`, `start`, `end` and `vector` (384 numbers).

`retrieve(query, k=3, store=...)` embeds the query with the same model, scores every chunk with `cosine_sim`, and returns the top k as `{id, text, score}`, sorted by descending score. No vector database is used.

## 4. Retrieval evaluation

A fixed-size chunk counts as correct if it overlaps the correct policy's section. The keyword baseline scores a chunk by how many query words (lowercased, stop words removed, via `clean_text`) appear in it. Chunks with no matching word are not returned.

| Method | hit@1 | hit@3 |
|---|---|---|
| Section chunks + embeddings | 10/12 (83.3%) | 11/12 (91.7%) |
| Fixed 200-character chunks + embeddings | 10/12 (83.3%) | 11/12 (91.7%) |
| Keyword baseline (section chunks) | 5/12 (41.7%) | 6/12 (50.0%) |

Top-1 result for each question (score in brackets; ✓ = correct policy at top 1):

| # | Question | Correct | Section | Fixed 200 | Keyword |
|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.4460) | F04 = P03/P04 (0.4105) | P04 (2) |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (0.5340) ✓ | F02 = P02 (0.4818) ✓ | P05 (1) |
| 3 | They forgot to include my raita | P03 | P03 (0.3080) ✓ | F03 = P02/P03 (0.2740) ✓ | none (0) |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (0.2763) ✓ | F04 = P03/P04 (0.2488) ✓ | P04 (1) ✓ |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 (0.5190) ✓ | F05 = P04/P05 (0.4708) ✓ | P02 (3) |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.5507) ✓ | F07 = P06/P07 (0.4994) ✓ | P01 (1) |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (0.4088) ✓ | F08 = P07 (0.4781) ✓ | P07 (3) ✓ |
| 8 | Can I use two coupons together? | P08 | P08 (0.4246) ✓ | F09 = P07/P08 (0.3796) ✓ | none (0) |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (0.4905) ✓ | F10 = P08/P09 (0.3646) ✓ | P09 (2) ✓ |
| 10 | The app freezes whenever I open the cart | P10 | P10 (0.5306) ✓ | F12 = P10/P11 (0.4110) ✓ | P10 (1) ✓ |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (0.6623) ✓ | F07 = P06/P07 (0.4840) | P11 (4) ✓ |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.3322) | F14 = P12 (0.3044) ✓ | P02 (1) |

### Where keywords fail but semantic retrieval succeeds

| # | Vocabulary gap |
|---|---|
| 2 | "money back in my bank account" vs "refunds go back to the original payment method" |
| 3 | "forgot to include" vs "missing or incorrect item" (no shared word at all) |
| 5 | "amount debited" vs "money is deducted"; "UPI" and "order" pulled the keywords to P02 |
| 6 | "pay by cash" vs "Cash on Delivery … paid online"; "order" vs "orders" don't match as words, so P01 won a tie |
| 8 | "coupons" vs "promo code" (no shared word at all) |

### Where semantic retrieval fails

- **Q1 (section and fixed):** "food reached after an hour" is closer to P04's "food … within 1 hour of delivery" than to P01, which talks about "30 minutes or more after the promised ETA". The question never says "late" or "delay". P01 is still second for the section chunker, so hit@3 succeeds.
- **Q12 (section):** "three days" and "who do I talk to" don't match P12's wording ("unresolved for 48 hours", "escalated to a senior care executive"). P12 is not in the top 3. The fixed chunker succeeds because F14 contains only the escalation text.
- **Q11 (fixed):** P11's Gold-membership text is split across F12 and F13, each mixed with another policy, so no single chunk is strongly about Gold delivery fees.

## 5. Prompt and mock LLM

`build_prompt(query, chunks, history)` in `src/llm.py` returns one string with the sections **Goal, Context, Constraint, Format, Example**, then History and Question. The static part (Goal, Constraint, Format and two worked examples, one answered with a citation and one refused) is in `prompts/system_prompt.md`. The Context lists each chunk with its source tag, e.g. `[P05] …`. An empty chunk list writes `INSUFFICIENT: no policy matched this question.`

`mock_llm(prompt)` is deterministic and makes no network calls. It reads the Context section, takes the first chunk only, drops the policy heading, keeps the first two sentences (under 80 words) and ends with the chunk's tag, e.g. `[P05]` or `[MEMORY]`. If the context is marked INSUFFICIENT, it returns exactly `No policy found for this question.`

`answer(query)` retrieves the top 3 chunks. If the top-1 score is below `MIN_SCORE`, it passes no chunks, so the prompt is marked insufficient. It then builds the prompt and calls `mock_llm`.

## 6. Hallucination check

| Query | Top-1 | Top-1 score | Expected | Answer ends with |
|---|---|---|---|---|
| 1. My food reached after an hour… | P04 | 0.4460 | P01 | [P04] ✗ |
| 2. How long until the money is back… | P02 | 0.5340 | P02 | [P02] ✓ |
| 3. They forgot to include my raita | P03 | 0.3080 | P03 | [P03] ✓ |
| 4. The biryani was stone cold… | P04 | 0.2763 | P04 | [P04] ✓ |
| 5. Amount debited from my UPI… | P05 | 0.5190 | P05 | [P05] ✓ |
| 6. Can I pay by cash for a 3000 rupee order? | P06 | 0.5507 | P06 | [P06] ✓ |
| 7. I changed my mind right after placing… | P07 | 0.4088 | P07 | [P07] ✓ |
| 8. Can I use two coupons together? | P08 | 0.4246 | P08 | [P08] ✓ |
| 9. I got a new SIM… | P09 | 0.4905 | P09 | [P09] ✓ |
| 10. The app freezes whenever I open the cart | P10 | 0.5306 | P10 | [P10] ✓ |
| 11. Do Gold members pay delivery fee… | P11 | 0.6623 | P11 | [P11] ✓ |
| 12. Nobody solved my issue for three days… | P03 | 0.3322 | P12 | [P03] ✗ |
| What is the capital of Australia? | P11 | 0.0207 | refuse | No policy found ✓ |
| Recommend a good laptop under 60000 rupees | P10 | 0.1381 | refuse | No policy found ✓ |
| How do I invest in mutual funds? | P02 | 0.0462 | refuse | No policy found ✓ |

**`MIN_SCORE = 0.2`.** Evidence: the lowest in-scope top-1 score is 0.2763 (Q4) and the highest out-of-scope one is 0.1381 (the laptop question). 0.2 sits roughly in the middle of that gap, leaving a margin on both sides.

**Results:**

- **10 of 12** in-scope questions return the correct policy ID.
- **0 of 12** are wrongly refused. Q1 and Q12 are answered from the wrong policy, not refused.
- **3 of 3** out-of-scope questions are correctly refused.

## 7. RAG vs fine-tuning

Care policies change often. The 30- and 60-minute delay limits or the INR 50 and INR 100 credits could be revised next month. With retrieval, updating the answer means editing `policies.md` and rebuilding the store, which takes seconds and needs no training data. A fine-tuned model would hold the old numbers in its weights until it was retrained on new examples, and in the meantime it would confidently quote outdated rules. Retrieval also shows its source: every answer cites a policy ID that a care agent can check, which a fine-tuned model can't do. And when nothing matches, retrieval can measure that (a low score) and refuse instead of guessing.

A trained model is the better tool for **predicting refund risk (Part B)**. There is no document that says which order will lead to a refund: the answer comes from patterns across thousands of past orders (delay, rating, weather), which only a model trained on labelled data can learn.
