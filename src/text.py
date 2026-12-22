"""Part C - ticket text cleaning, TF-IDF and two ticket classifiers."""

import math
import re

import joblib
import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from src.data import read_tickets

TFIDF_MODEL_PATH = "models/ticket_tfidf_v1.pkl"
MLP_MODEL_PATH = "models/ticket_mlp_v1.pt"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CATEGORIES = [
    "late_delivery",
    "wrong_or_missing_item",
    "payment_failure",
    "refund_status",
    "food_quality",
    "app_or_account",
]

# Negations change the meaning of a complaint ("not arrived"), so we keep them.
STOP_WORDS = ENGLISH_STOP_WORDS - {"not", "no", "never"}
STEMMER = PorterStemmer()

URL_RE = re.compile(r"https?://\S+|www\.\S+")
ORDER_REF_RE = re.compile(r"(order\s*)?#?\s*ord\d+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
NON_LETTER_RE = re.compile(r"[^a-z\s]")  # punctuation and digits


def clean_text(s):
    """Lowercase, strip URLs/order refs/mentions/hashtags, punctuation and digits, tokenise."""
    s = str(s).lower()
    s = URL_RE.sub(" ", s)
    s = ORDER_REF_RE.sub(" ", s)  # before hashtags, so "#ord000123" goes as a whole
    s = MENTION_RE.sub(" ", s)
    s = HASHTAG_RE.sub(" ", s)
    s = NON_LETTER_RE.sub(" ", s)
    return s.split()


def preprocess(s):
    """clean_text, then remove stop words and apply Porter stemming."""
    return [STEMMER.stem(w) for w in clean_text(s) if w not in STOP_WORDS]


def light_clean(s):
    """Cleaned but not stemmed text, for sentence embeddings."""
    return " ".join(clean_text(s))


def tfidf_manual(corpus, doc_index, term):
    """TF-IDF of one term in one document.

    corpus: list of documents, each a list of tokens (e.g. preprocess output).
    tf  = count of term in the document / total terms in the document
    idf = log(total documents / documents containing the term)
    """
    doc = corpus[doc_index]
    tf = doc.count(term) / len(doc)
    df = sum(1 for d in corpus if term in d)
    idf = math.log(len(corpus) / df)
    return tf * idf


def matrix_stats(texts):
    """Vocabulary size, shape and % zero cells of the BoW and TF-IDF matrices."""
    rows = {}
    for name, vec in [
        ("bag_of_words", CountVectorizer(analyzer=preprocess)),
        ("tf_idf", TfidfVectorizer(analyzer=preprocess)),
    ]:
        m = vec.fit_transform(texts)
        rows[name] = {
            "vocabulary": len(vec.vocabulary_),
            "shape": m.shape,
            "zero_cells_pct": 100 * (1 - m.nnz / (m.shape[0] * m.shape[1])),
        }
    return pd.DataFrame(rows).T


def split_tickets(tickets):
    """80/20 split stratified on category (random_state=42)."""
    return train_test_split(
        tickets["ticket_text"],
        tickets["category"],
        test_size=0.2,
        stratify=tickets["category"],
        random_state=42,
    )


def report(y_true, y_pred):
    """Per-class metrics table, macro-F1 and the 6 x 6 confusion matrix."""
    per_class = pd.DataFrame(
        classification_report(
            y_true, y_pred, labels=CATEGORIES, output_dict=True, zero_division=0
        )
    ).T
    cm = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=CATEGORIES),
        index=CATEGORIES,
        columns=CATEGORIES,
    )
    return per_class.loc[CATEGORIES], f1_score(y_true, y_pred, average="macro"), cm


# ---------- Classifier 1: TF-IDF + logistic regression ----------


def train_tfidf_classifier(X_train, y_train):
    """TF-IDF (fitted on training tickets only) + logistic regression."""
    model = make_pipeline(
        TfidfVectorizer(analyzer=preprocess),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    return model.fit(X_train, y_train)


# ---------- Classifier 2: sentence embeddings + PyTorch network ----------

_encoder = None


def get_encoder():
    """Load all-MiniLM-L6-v2 once and reuse it (also used by Parts D and E)."""
    global _encoder
    if _encoder is None:
        from sentence_transformers import SentenceTransformer
        _encoder = SentenceTransformer(EMBEDDING_MODEL)
    return _encoder


def encode(texts):
    """Embed texts as they are, shape (n, 384)."""
    vectors = get_encoder().encode(list(texts))
    assert vectors.shape[1] == 384, vectors.shape
    return vectors


def embed(texts):
    """all-MiniLM-L6-v2 embeddings of lightly cleaned texts, shape (n, 384)."""
    return encode([light_clean(t) for t in texts])


def make_mlp(n_classes=6, hidden=64, dropout=0.3):
    """384 -> hidden -> ReLU -> Dropout -> n_classes (raw logits)."""
    from torch import nn

    return nn.Sequential(
        nn.Linear(384, hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, n_classes),
    )


def train_mlp(X_train, y_train, epochs=200, lr=1e-3):
    """Full-batch training with Adam; returns the model and the loss log."""
    import torch
    from torch import nn

    torch.manual_seed(42)
    X = torch.tensor(X_train, dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.long)
    model = make_mlp()
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    log = []
    model.train()
    for epoch in range(1, epochs + 1):
        optimiser.zero_grad()  # 1. clear gradients
        logits = model(X)  # 2. forward pass
        loss = loss_fn(logits, y)  # 3. loss on raw logits
        loss.backward()  # 4. backward pass
        optimiser.step()  # 5. update parameters
        if epoch % 10 == 0:
            log.append({"epoch": epoch, "train_loss": loss.item()})
    return model, pd.DataFrame(log).set_index("epoch")


def mlp_predict_proba(model, X):
    """Class probabilities in evaluation mode, without gradients."""
    import torch

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32))
    return torch.softmax(logits, dim=1).numpy()


# ---------- Routing ----------

_router = None


def load_mlp(path=MLP_MODEL_PATH):
    """Rebuild the network and load the saved weights."""
    import torch

    model = make_mlp()
    model.load_state_dict(torch.load(path))
    return model.eval()


def classify_ticket(text):
    """Route a message with the chosen classifier (embeddings + MLP).

    Returns (category, confidence), where confidence is the top softmax probability.
    """
    global _router
    if _router is None:
        _router = load_mlp()
    proba = mlp_predict_proba(_router, embed([text]))[0]
    best = int(np.argmax(proba))
    return CATEGORIES[best], float(proba[best])


def wrong_predictions(texts, y_true, y_pred, name):
    """Test tickets a classifier got wrong."""
    out = pd.DataFrame(
        {"ticket_text": list(texts), "true": list(y_true), "predicted": list(y_pred)}
    )
    out = out[out["true"] != out["predicted"]]
    return out.assign(classifier=name)


if __name__ == "__main__":
    import torch

    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 120)
    tickets = read_tickets()
    texts = tickets["ticket_text"]

    print("== 1. cleaning ==")
    for s in texts.sample(5, random_state=42):
        print(repr(s), "->", clean_text(s), "->", preprocess(s))
    leftovers = sum(
        bool(re.search(r"https?|www|@|#|ord\d|[^a-z ]", " ".join(clean_text(s))))
        for s in texts
    )
    print("tickets with leftovers after clean_text:", leftovers)

    print("\n== 2. BoW and TF-IDF ==")
    print(matrix_stats(texts).to_string())
    corpus = [preprocess(s) for s in texts]
    doc_index = int(texts[texts.str.contains("refund")].index[0])
    doc = corpus[doc_index]
    term = STEMMER.stem("refund")
    df = sum(1 for d in corpus if term in d)
    print("ticket", doc_index, repr(texts[doc_index]))
    print("tokens", doc)
    print(f"count={doc.count(term)} total={len(doc)} N={len(corpus)} df={df}")
    print("tfidf_manual:", round(tfidf_manual(corpus, doc_index, term), 6))
    top = {w: tfidf_manual(corpus, doc_index, w) for w in set(doc)}
    print("top 5:", sorted(top.items(), key=lambda kv: -kv[1])[:5])

    print("\n== 3. class balance ==")
    print(tickets["category"].value_counts().to_dict())

    X_train, X_test, y_train, y_test = split_tickets(tickets)

    print("\n== 4. TF-IDF + logistic regression ==")
    tfidf_model = train_tfidf_classifier(X_train, y_train)
    tfidf_pred = tfidf_model.predict(X_test)
    per_class, macro, cm = report(y_test, tfidf_pred)
    print(per_class.round(4).to_string())
    print("macro-F1:", round(macro, 4))
    print(cm.to_string())
    joblib.dump(tfidf_model, TFIDF_MODEL_PATH)

    print("\n== 5. embeddings + MLP ==")
    E_train, E_test = embed(X_train), embed(X_test)
    index = {c: i for i, c in enumerate(CATEGORIES)}
    mlp, loss_log = train_mlp(E_train, y_train.map(index).to_numpy())
    print(loss_log.round(4).to_string())
    mlp_pred = [CATEGORIES[i] for i in mlp_predict_proba(mlp, E_test).argmax(1)]
    train_pred = [CATEGORIES[i] for i in mlp_predict_proba(mlp, E_train).argmax(1)]
    per_class2, macro2, cm2 = report(y_test, mlp_pred)
    print(per_class2.round(4).to_string())
    print(
        "macro-F1 test:",
        round(macro2, 4),
        "train:",
        round(f1_score(y_train, train_pred, average="macro"), 4),
    )
    print(cm2.to_string())
    torch.save(mlp.state_dict(), MLP_MODEL_PATH)

    print("\n== 6. compare and errors ==")
    compare = pd.DataFrame(
        {
            "tfidf_logistic": per_class["f1-score"],
            "embeddings_mlp": per_class2["f1-score"],
        }
    )
    compare.loc["macro_f1"] = [macro, macro2]
    print(compare.round(4).to_string())
    errors = pd.concat(
        [
            wrong_predictions(X_test, y_test, mlp_pred, "embeddings_mlp"),
            wrong_predictions(X_test, y_test, tfidf_pred, "tfidf_logistic"),
        ]
    )
    print(errors.to_string())
    print(classify_ticket("my order has not arrived and it is late"))
