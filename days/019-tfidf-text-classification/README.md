# Day 019: Text classification with TF-IDF + linear model on a generated corpus

**Question:** can a bag-of-words linear model route maintenance tickets to the right team, and does the score survive new wording and typos?

**Data:** 1,500 generated factory tickets per corpus, 5 teams (electrical, mechanical, hydraulic, network, software), no exact duplicates.
Each ticket = opening + one of 12 hand-written fault phrases per team + closing; 60% also name a part of *another* team ("it is not the fuse").
Means over 5 generated corpora, 4-fold cross-validation.

The same corpus, split in two ways (macro F1, ± std over corpora):

| Model | Random split | Unseen phrases |
|---|---|---|
| Majority class | 0.067 | 0.148 |
| Word counts + naive Bayes | 1.000 | 0.557 ± 0.048 |
| **Word TF-IDF + logistic regression** | 1.000 | **0.625 ± 0.047** |
| Word 1–2-gram TF-IDF + linear SVM | 1.000 | 0.592 ± 0.039 |
| Char 2–5-gram TF-IDF + logistic regression | 1.000 | 0.607 ± 0.035 |

Typos in the test tickets only (macro F1, unseen phrases):

| Model | 0% | 5% | 10% | 20% | 30% of letters |
|---|---|---|---|---|---|
| Word counts + naive Bayes | 0.557 | 0.498 | 0.448 | 0.359 | 0.311 |
| Word TF-IDF + logistic regression | **0.625** | 0.549 | 0.484 | 0.385 | 0.326 |
| Word 1–2-gram TF-IDF + linear SVM | 0.592 | 0.525 | 0.463 | 0.365 | 0.320 |
| **Char 2–5-gram TF-IDF + logistic regression** | 0.607 | **0.582** | **0.560** | **0.510** | **0.467** |

Misleading remarks hurt too: word TF-IDF + logistic regression gets 0.707 accuracy on tickets without one and 0.578 with one.

![result](result.png)

**Takeaway:** a random split on templated text gives a perfect but meaningless 1.000; holding out whole phrases shows the real level, about 0.6, where the four text models differ by only 0.07 (std about 0.04).
Choose character n-grams if the text is typed by hand: they lose 0.05 F1 at 10% typos, word TF-IDF loses 0.14.

Run: `python main.py` (about 17 s on CPU)
