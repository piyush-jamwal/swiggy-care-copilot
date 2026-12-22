# Swiggy Care Copilot

## Overview

A care assistant for a Swiggy-style food delivery service, built on synthetic data. It has six parts:

- **A. Data:** audit and clean 4,080 raw orders (4,000 unique), engineer features, and run EDA.
- **B. Refund-risk model:** segment customers with K-Means, then predict `refund_requested`. The champion is tuned XGBoost, with a cost-based threshold of 0.2 and a fairness check.
- **C. Ticket triage:** clean the ticket text, implement TF-IDF by hand, and compare a TF-IDF classifier with sentence embeddings + a PyTorch MLP.
- **D. Policy RAG:** chunk the 12 policies, retrieve with cosine similarity, and answer with a grounded prompt and a deterministic mock LLM.
- **E. Agent:** a rule-based Perceive → Reason → Act → Observe agent with four tools and three kinds of memory.
- **F. Serving:** a FastAPI app, batch versus real-time prediction, a model card, and monitoring.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the `all-MiniLM-L6-v2` sentence-embedding model (about 90 MB) from Hugging Face. No other network access is needed, and no LLM API is called.

## How to reproduce

Run from the project root, in this order. Every step uses `random_state=42` (the data generator uses its own fixed seed, 2604).

```bash
python src/generate_data.py   # optional: data/raw/ is already committed and is never edited
python -m src.data            # audit + clean -> data/processed/orders_clean.csv
python -m src.features        # features -> data/processed/orders_features.csv
python -m src.eda             # numbers in docs/eda_findings.md
python -m src.segments        # K-Means -> orders_model.csv, customer_segments.csv, models/segmenter.pkl
python -m src.train           # Part B models -> models/model_v1.pkl, models/model_v2.pkl
python -m src.predict         # predict_one / predict_batch, 1e-9 agreement check, timings
python -m src.text            # Part C -> models/ticket_tfidf_v1.pkl, models/ticket_mlp_v1.pt
python -m src.rag             # Part D retrieval evaluation -> data/processed/policy_store.jsonl
python -m src.llm             # prompt + mock LLM, MIN_SCORE check
python -m src.tools           # tool checks
python -m src.agent           # 12-turn session + 8 scenarios (docs/agent_report.md)
uvicorn app:app --host 127.0.0.1 --port 8000   # API; in a second terminal:
python -m src.api_requests    # the requests in docs/api_log.md
```

## Repository layout

```
app.py                  FastAPI app: /health, /predict-risk, /triage, /ask
requirements.txt        pinned versions
data/raw/               generated raw data (orders.csv, tickets.csv, policies.md); never edited
data/processed/         cleaned orders, features, segments, predictions, policy vector store
models/                 model_v1.pkl, model_v2.pkl, segmenter.pkl, ticket classifiers, model_registry.md
prompts/system_prompt.md  RAG system prompt (Goal, Constraint, Format, Example)
src/generate_data.py    synthetic data generator
src/data.py             Part A: audit and cleaning
src/features.py         Part A: feature engineering
src/eda.py              Part A: EDA numbers
src/segments.py         Part B: customer segments (K-Means)
src/train.py            Part B: training, tuning, threshold, importance, fairness
src/predict.py          Parts B/F: load_model, predict_one, predict_batch, timings
src/text.py             Part C: text cleaning, manual TF-IDF, classifiers, classify_ticket
src/rag.py              Part D: chunking, cosine similarity, retrieval, evaluation
src/llm.py              Part D: build_prompt, mock_llm, answer
src/tools.py            Part E: the four agent tools
src/memory.py           Part E: buffer, key facts, vector memory
src/agent.py            Part E: run_agent and the rule table
src/api_requests.py     Part F: sends the logged API requests
docs/                   data_audit, eda_findings, modelling_report, text_report,
                        rag_report, agent_report, api_log
notebooks/              (empty; all work is in src/)
```

## Versions used

| Component | Version |
|---|---|
| Python | 3.12.7 |
| NumPy | 2.5.5 |
| pandas | 3.1.2 |
| scikit-learn | 1.10.0 |
| XGBoost | 3.4.1 |
| joblib | 1.6.0 |
| NLTK | 3.10.4 |
| PyTorch | 2.16.0 |
| sentence-transformers | 6.3.0 (model `all-MiniLM-L6-v2`) |
| FastAPI | 0.168.4 |
| uvicorn | 0.58.0 |
| pydantic | 2.14.4 |
| httpx | 0.29.0 |

The brief's reference run used pandas 3.1.1. With pandas 3.1.2 the generated data
matches every reference count in the brief: `orders.csv` has 4,080 rows and 21
columns, with 80 exact duplicates, 4,000 unique orders and 1,048 customers;
`restaurant_rating` has 169 missing values and `customer_age` 195 (165 and 189
after removing duplicates); 427 refunds (10.675 percent); 8 injected outliers;
`tickets.csv` has 900 rows, 150 per category; `policies.md` has 12 policies.

## Results summary

All numbers are copied from the reports in `docs/`. All are test-set results unless stated otherwise.

| Part | Model / method | Metric | Value | Source |
|---|---|---|---|---|
| B | Champion: tuned XGBoost (`model_v2.pkl`) | CV ROC AUC (5-fold) | 0.7722 ± 0.0298 | modelling_report §5 |
| B | Champion | Test ROC AUC | 0.7908 | modelling_report §5 |
| B | Champion at `RISK_THRESHOLD = 0.2` | Precision / Recall / F1 | 0.3838 / 0.4471 / 0.4130 | modelling_report §6 |
| B | Champion at 0.2 | Accuracy (692 of 800) / cost | 0.8650 / INR 6,555 | modelling_report §6 |
| B | Baseline (always "no refund") | Accuracy / recall | 0.8938 / 0.0 | modelling_report §3 |
| C | TF-IDF + logistic regression | Macro-F1 | 0.9500 | text_report §4 |
| C | Embeddings + MLP (used by `classify_ticket`) | Macro-F1 | 0.9778 | text_report §5 |
| D | Section chunks + embeddings | hit@1 / hit@3 | 10/12 / 11/12 | rag_report §4 |
| D | Fixed 200-character chunks + embeddings | hit@1 / hit@3 | 10/12 / 11/12 | rag_report §4 |
| D | Keyword baseline | hit@1 / hit@3 | 5/12 / 6/12 | rag_report §4 |
| D | `MIN_SCORE = 0.2` | out-of-scope refused / in-scope wrongly refused | 3/3 / 0/12 | rag_report §6 |
| E | Agent scenarios | matched expected | 8/8 | agent_report §5 |
| F | `predict_one` vs `predict_batch` (20 orders) | largest difference | 0.0 | api_log §3 |

## Model card

**Model:** refund-risk classifier v2 (`models/model_v2.pkl`, tuned XGBoost). The ticket classifier (embeddings + MLP, `models/ticket_mlp_v1.pt`) and the RAG/agent components are listed in the results table above.

- **Intended use:** rank delivered orders by the chance that the customer asks for a refund, so the care team can check high-risk orders first and offer help proactively. It is a support tool for prioritising work. It must not be used to refuse, delay or reduce a refund, or to judge an individual customer.
- **Data:** **synthetic.** 4,000 unique orders (January to June 2026, 10 cities, 1,048 customers) made by `src/generate_data.py` with a fixed seed, with a 10.7% refund rate. Training used an 80/20 stratified split (3,200 / 800, `random_state=42`). It is not real Swiggy data, so real customer behaviour may differ.
- **Inputs:** order, delivery, restaurant and customer columns of `orders_clean.csv`, plus engineered features (delay, delay ratio, value per item, date parts, one-hots) and the K-Means customer segment. The label `refund_requested` is never an input.
- **Metrics (test set, 800 orders):** ROC AUC 0.7908 (CV 0.7722 ± 0.0298). At threshold 0.2: precision 0.3838, recall 0.4471, F1 0.4130, cost INR 6,555, the cheapest of the thresholds tried. The strongest features are `delay_min`, `delay_ratio`, `actual_delivery_min` and `restaurant_rating`.
- **Fairness (Metro vs Tier-2, threshold 0.2):** Tier-2 orders are flagged more often (17.5% vs 11.0%) with lower precision (0.31 vs 0.41) but slightly higher recall (0.50 vs 0.43), with almost equal refund rates. Tier-2 customers therefore get more false alarms. This is acceptable only because a flag triggers an extra check, never a penalty. Tier-2 has only 18 test refunds, so these gaps are uncertain (modelling_report §8).
- **Known limitations:**
  - The data is synthetic.
  - Recall is only 0.45, so more than half of refunds are missed.
  - The threshold was chosen on the same test set it is reported on, so its cost is slightly optimistic.
  - Only six months of data, so there is no seasonality beyond that.
  - The model has no information about food quality or the ticket text.
  - Probabilities are not calibrated.
- **Human oversight rule:** the model only puts orders in a queue. A care agent must review every flagged order before any action, and any refund refusal, account restriction or compensation above the P01 amounts needs a person's decision. The `/ask` agent may quote the P01 credit automatically, because it is a fixed policy rule and not a model decision.

## Monitoring and retraining

| Signal | Baseline (training data) | How we measure it | Trigger that starts retraining |
|---|---|---|---|
| Refund rate | 10.7% of orders | weekly share of orders with `refund_requested = 1` | outside 8% to 13.5% for two weeks in a row |
| Delivery delay distribution | mean delay 14.4 min; 8.6% of orders late by 30 min or more | weekly mean `delay_min` and population stability index (PSI) of `delay_min` against the training data | PSI > 0.2, or mean delay moves by more than 5 minutes |
| Model quality on new labelled orders | test ROC AUC 0.7908, recall 0.4471 at 0.2 | monthly ROC AUC and recall on last month's orders, once refund labels arrive | ROC AUC < 0.74 or recall < 0.35 |
| Ticket category mix | each category 16.7% (150 of 900) | weekly share of each `/triage` category, and the median confidence | any category's share changes by more than 10 percentage points, or the median confidence drops below 0.80 |
| Policy retrieval misses | 0 of 12 in-scope questions refused | weekly share of `/ask` policy answers that are "No policy found" | above 20%: review the questions, then add policies or retune `MIN_SCORE` |

Retraining means: rebuild the features on the new data version, re-run `python -m src.train`, and compare the new model with v2 on the same held-out month. Register it as v3 in `models/model_registry.md` only if it is better, and re-check fairness before it is deployed.

## Versioning

- **Git (code and text):** `src/`, `app.py`, `prompts/`, `docs/`, `requirements.txt`, `README.md` and `models/model_registry.md`. These are small text files, so line-by-line diffs and code review are useful.
- **A data-and-model version control system such as DVC:** `data/raw/`, `data/processed/` (including `policy_store.jsonl`) and the binary models in `models/` (`*.pkl`, `*.pt`). Git would store each changed binary or CSV in full, and the files grow as new data arrives. DVC keeps them in remote storage and commits only a small `.dvc` pointer (a hash) to Git, so each code commit names the exact data and model versions it used. In this capstone they are committed to Git directly, because the brief requires everything on `main` and the files are small.
- **Why code alone cannot reproduce a model:** the model's weights depend on the exact rows it was trained on. The same `train.py` on a different version of `orders_clean.csv` (more orders, a fixed duplicate, a new median for imputation) gives a different split, different segments and different trees, and so different predictions. To reproduce v2 you need the code commit, the data version, the library versions (`requirements.txt`) and the seed together.

## Responsible AI checklist

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | Data representativeness | **Not met** (documented) | The data is synthetic, with 10 cities and only 166 Tier-2 test orders, and does not represent real customers. Stated in the Model card; Tier-2 sample-size warning in `docs/modelling_report.md` §8. Real data is needed before use. |
| 2 | Missing data and outliers handled | Met | `docs/data_audit.md` §2: duplicates removed, medians for `restaurant_rating`/`customer_age`, high values flagged not deleted. `docs/eda_findings.md` (b) IQR outliers |
| 3 | Bias evaluated on all groups | Met (for city tier) | `docs/modelling_report.md` §8: Metro vs Tier-2 flag rate, recall and precision, with a mitigation. Other groups (age, membership) were not checked; that is the next step |
| 4 | Stability under cross-validation | Met | `docs/modelling_report.md` §4–5: 5-fold stratified CV, mean ± std for every model (champion 0.7722 ± 0.0298) |
| 5 | Explainability | Met | `docs/modelling_report.md` §7: L1/L2 coefficients, impurity and permutation importance. The agent's trace and rule table are in `docs/agent_report.md` §2 |
| 6 | Privacy | Met | Synthetic data with IDs only (no names, phones or addresses). The agent keeps memory per session in RAM only, and nothing is sent to an external service (mock LLM, local embeddings): `src/memory.py`, `src/llm.py` |
| 7 | Human oversight for high-risk decisions | Met | Model card → Human oversight rule. Flags only queue orders; refusals and extra compensation need a person |
| 8 | Continuous monitoring | Met (planned) | README → Monitoring and retraining: five signals with triggers. Not yet automated, because there is no production deployment |

