# Text Report

All numbers come from `python -m src.text`, which uses `data/raw/tickets.csv` (900 tickets).

## 1. Text cleaning

`clean_text(s)` in `src/text.py` works in this order:

1. Lowercase.
2. Remove web addresses, order references (such as `order #ORD000123`), user mentions and hashtags with regular expressions. Order references go before hashtags, so `#ord000123` is removed whole.
3. Remove punctuation and digits (anything that isn't a letter or a space).
4. Tokenise by splitting on whitespace.

After `clean_text`, none of the 900 tickets contains a web address, mention, hashtag, order reference, punctuation mark or digit.

`preprocess(s)` then removes stop words (scikit-learn's English list, minus "not", "no" and "never", because negations matter in complaints such as "has not arrived") and applies the **Porter stemmer** from NLTK.

| # | Original ticket | `clean_text` | `preprocess` |
|---|---|---|---|
| 3 | incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent | incomplet order deliv raita absent |
| 14 | kyc verification is stuck and I cannot continue @support #worstservice | kyc verification is stuck and i cannot continue | kyc verif stuck continu |
| 13 | how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help | day refund reflect dinner delay help |
| 1 | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent | got paneer instead chicken wrong item deliv urgent |
| 0 | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint |

### Stemming vs lemmatization

We chose **stemming** (Porter). WordNet lemmatization, by default, treats every word as a noun:

| Word | Porter stem (chosen) | WordNet lemma |
|---|---|---|
| cancelled | cancel | cancelled |
| arrived | arriv | arrived |
| delivery | deliveri | delivery |

Stemming suits care routing because it merges every form of a complaint word ("cancel", "cancelled", "cancelling") into one feature, without needing part-of-speech tags. The stems are not real words, but that doesn't matter here: they only feed the classifier, and no customer reads them.

## 2. Bag of Words and TF-IDF

Both are built over the preprocessed tickets (`analyzer=preprocess`).

| Matrix | Vocabulary size | Shape | Zero cells |
|---|---|---|---|
| Bag of Words | 173 | 900 × 173 | 95.99% |
| TF-IDF | 173 | 900 × 173 | 95.99% |

Both matrices have the same zero cells, because TF-IDF only reweights the counts that are already non-zero.

### `tfidf_manual` worked example

Ticket 0: "I was promised a refund but nothing has come back to my account, very disappointed!!!"

Preprocessed: `['promis', 'refund', 'come', 'account', 'disappoint']`. The stem of "refund" is `refund`.

1. tf = count of `refund` in the ticket / total terms = 1 / 5 = **0.2**
2. N = 900 tickets; `refund` appears in df = 129 tickets
3. idf = ln(900 / 129) = ln(6.976744) = **1.942582**
4. tf-idf = 0.2 × 1.942582 = **0.388516**

`tfidf_manual(corpus, 0, "refund")` returns **0.388516**, the same to six decimal places.

Top 5 terms of ticket 0 under `tfidf_manual` (each has tf = 1/5):

| Term | df | idf | tf-idf |
|---|---|---|---|
| come | 25 | 3.5835 | 0.7167 |
| promis | 54 | 2.8134 | 0.5627 |
| account | 66 | 2.6127 | 0.5225 |
| disappoint | 71 | 2.5397 | 0.5079 |
| refund | 129 | 1.9426 | 0.3885 |

Rarer words score higher. `refund` is the most common term in this ticket, so it scores lowest.

## 3. Class balance

| Category | Tickets |
|---|---|
| late_delivery | 150 |
| wrong_or_missing_item | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| food_quality | 150 |
| app_or_account | 150 |

The classes are perfectly balanced. After the 80/20 split (stratified on category, `random_state=42`), there are 720 training and 180 test tickets, 30 per class in the test set.

## 4. Classifier 1: TF-IDF + logistic regression

Pipeline: `TfidfVectorizer(analyzer=preprocess)` + `LogisticRegression(max_iter=1000)`. The vectoriser is fitted on the training tickets only. Saved to `models/ticket_tfidf_v1.pkl`.

| Category | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| late_delivery | 0.9355 | 0.9667 | 0.9508 | 30 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 | 30 |
| payment_failure | 0.9375 | 1.0000 | 0.9677 | 30 |
| refund_status | 1.0000 | 0.9000 | 0.9474 | 30 |
| food_quality | 1.0000 | 0.9333 | 0.9655 | 30 |
| app_or_account | 0.9032 | 0.9333 | 0.9180 | 30 |

**Macro-F1: 0.9500**

Confusion matrix (rows = true, columns = predicted):

| True \ Predicted | late_delivery | wrong_or_missing_item | payment_failure | refund_status | food_quality | app_or_account |
|---|---|---|---|---|---|---|
| late_delivery | 29 | 0 | 0 | 0 | 0 | 1 |
| wrong_or_missing_item | 1 | 29 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 30 | 0 | 0 | 0 |
| refund_status | 0 | 1 | 1 | 27 | 0 | 1 |
| food_quality | 0 | 1 | 0 | 0 | 28 | 1 |
| app_or_account | 1 | 0 | 1 | 0 | 0 | 28 |

Every row sums to 30.

## 5. Classifier 2: sentence embeddings + PyTorch network

- **Input:** tickets lightly cleaned with `clean_text` (not stemmed), encoded with `all-MiniLM-L6-v2`. The code asserts that the embedding matrix has 384 columns.
- **Network:** `Linear(384, 64)` → `ReLU` → `Dropout(0.3)` → `Linear(64, 6)`, 25,030 parameters. It outputs raw logits.
- **Loss:** `nn.CrossEntropyLoss` on the raw logits and integer class indices.
- **Optimiser:** Adam, learning rate **0.001**, full batch, **200 epochs**, `torch.manual_seed(42)`.
- **Training loop:** clear gradients → forward pass → loss → backward pass → parameter update, in that order.
- **Regularisation: dropout (0.3).** With only 720 training tickets and 25,030 parameters, the network could memorise the training set. Dropout randomly switches off 30% of the hidden units at each step, so it can't rely on any single one.
- **Evaluation:** `model.eval()` inside `torch.no_grad()`, so dropout is off and no gradients are computed.
- Weights saved to `models/ticket_mlp_v1.pt`.

Training loss every 10 epochs:

| Epoch | Loss | Epoch | Loss |
|---|---|---|---|
| 10 | 1.7281 | 110 | 0.3685 |
| 20 | 1.6179 | 120 | 0.3134 |
| 30 | 1.4671 | 130 | 0.2821 |
| 40 | 1.2972 | 140 | 0.2493 |
| 50 | 1.1068 | 150 | 0.2160 |
| 60 | 0.9407 | 160 | 0.2039 |
| 70 | 0.7632 | 170 | 0.1804 |
| 80 | 0.6362 | 180 | 0.1613 |
| 90 | 0.5209 | 190 | 0.1618 |
| 100 | 0.4385 | 200 | 0.1403 |

| Category | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| late_delivery | 1.0000 | 0.9667 | 0.9831 | 30 |
| wrong_or_missing_item | 0.9677 | 1.0000 | 0.9836 | 30 |
| payment_failure | 1.0000 | 1.0000 | 1.0000 | 30 |
| refund_status | 0.9655 | 0.9333 | 0.9492 | 30 |
| food_quality | 1.0000 | 0.9667 | 0.9831 | 30 |
| app_or_account | 0.9375 | 1.0000 | 0.9677 | 30 |

**Macro-F1: 0.9778 on test** (0.9750 on the training set, in evaluation mode).

Confusion matrix (rows = true, columns = predicted):

| True \ Predicted | late_delivery | wrong_or_missing_item | payment_failure | refund_status | food_quality | app_or_account |
|---|---|---|---|---|---|---|
| late_delivery | 29 | 0 | 0 | 0 | 0 | 1 |
| wrong_or_missing_item | 0 | 30 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 30 | 0 | 0 | 0 |
| refund_status | 0 | 1 | 0 | 28 | 0 | 1 |
| food_quality | 0 | 0 | 0 | 1 | 29 | 0 |
| app_or_account | 0 | 0 | 0 | 0 | 0 | 30 |

**Overfitting:** the training loss falls smoothly from 1.73 to 0.14 without levelling off at zero, and the training macro-F1 (0.975) is almost the same as the test macro-F1 (0.978). So the network is not overfitting: dropout and the small hidden layer keep it from memorising the 720 training tickets.

## 6. Comparison and errors

| Category | TF-IDF + logistic F1 | Embeddings + MLP F1 |
|---|---|---|
| late_delivery | 0.9508 | 0.9831 |
| wrong_or_missing_item | 0.9508 | 0.9836 |
| payment_failure | 0.9677 | 1.0000 |
| refund_status | 0.9474 | 0.9492 |
| food_quality | 0.9655 | 0.9831 |
| app_or_account | 0.9180 | 0.9677 |
| **Macro-F1** | **0.9500** | **0.9778** |

### Wrong predictions

The embeddings + MLP classifier (the better one) made 4 errors, so we add the TF-IDF classifier's errors after them.

| # | Ticket text | True | Predicted | Classifier | Likely cause |
|---|---|---|---|---|---|
| 1 | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | Both | **Second distracting complaint.** The wrong-item complaint is longer and more specific than the refund one. |
| 2 | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | Both | **Second distracting complaint.** "App crashes" and "cart" are strong app words. |
| 3 | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | Embeddings + MLP | **Second complaint plus vocabulary overlap.** "Refund" and "account" pull towards refund_status, and "account" also suggests app_or_account. |
| 4 | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | Both | **Vocabulary overlap.** "Tracker is stuck" sounds like an app fault, and the second complaint is entirely about the app. |
| 5 | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | TF-IDF | **Ambiguity and vocabulary overlap.** Both complaints are about money leaving or not reaching the bank, which is what payment_failure tickets say too. |
| 6 | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | wrong_or_missing_item | late_delivery | TF-IDF | **Second distracting complaint.** The late-delivery half uses common late_delivery phrases, while "not in the package" is a rarer way to say "missing". |
| 7 | FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART | food_quality | app_or_account | TF-IDF | **Second distracting complaint.** "Hair" and "unhygienic" are rare words, so TF-IDF relies on the more frequent app words. |

**Choice for routing (Parts E and F): embeddings + MLP**, used by `classify_ticket(text)` in `src/text.py`. It has the higher macro-F1 (0.978 vs 0.950) and is at least as good on every category. Because embeddings capture meaning rather than exact words, it should also cope better with paraphrases that never appear in the training tickets.

**Limitation:** this choice was made on the test set, so its score is slightly optimistic.

`classify_ticket("my order has not arrived and it is late")` returns `('late_delivery', 0.9364)`.
