# Day 020: Calibrated probabilities

**Question:** when a classifier says "70%", does it happen 70% of the time, and does calibration fix it when it does not?

**Data:** synthetic binary data (14 features, 36% positives) drawn from a known probability, so the true answer is available as a reference.
2,000 training, 2,000 calibration and 20,000 test cases; means over 5 generated datasets.
The calibrator (Platt sigmoid or isotonic) is fitted only on the calibration set; the trained model stays frozen.

Expected calibration error (ECE, 15 bins) and Brier score, lower is better:

| Model | ECE raw | ECE sigmoid | ECE isotonic | Brier raw | Brier sigmoid | Brier isotonic |
|---|---|---|---|---|---|---|
| Logistic regression | **0.011** | 0.015 | 0.020 | **0.1667** | 0.1668 | 0.1680 |
| Gaussian naive Bayes | 0.119 | 0.044 | **0.021** | 0.1906 | 0.1750 | **0.1725** |
| Linear SVM (sigmoid of the margin) | 0.130 | **0.015** | 0.021 | 0.1881 | **0.1669** | 0.1680 |
| Random forest | **0.018** | 0.021 | 0.022 | **0.1709** | 0.1711 | 0.1719 |
| Gradient boosting (300 rounds, no early stopping) | 0.148 | **0.018** | 0.026 | 0.1975 | **0.1715** | 0.1727 |
| *True probability* | *0.008* | | | *0.1472* | | |

Does it matter for decisions? Inspect when p > 0.1 (inspection costs 1, missed failure costs 10; always inspecting costs 1.000 per case):

| Model | Raw | Sigmoid | Isotonic |
|---|---|---|---|
| Logistic regression | 0.924 | 0.926 | 0.925 |
| Gaussian naive Bayes | 1.039 | 1.000 | **0.942** |
| Linear SVM | 1.000 | 0.927 | 0.927 |
| Random forest | 0.941 | 0.946 | 0.953 |
| Gradient boosting | 1.271 | **0.936** | 0.937 |
| *True probability* | *0.865* | | |

Ranking does not improve: AUC is identical after sigmoid and 0.001–0.003 lower after isotonic, which creates ties.

![result](result.png)

**Takeaway:** overconfident boosting was worse than inspecting everything (cost 1.27 vs 1.00) until a sigmoid calibrator cut its ECE from 0.148 to 0.018, with the same AUC.
Check the reliability diagram first: logistic regression and the random forest were already honest here, and calibrating them on only 50 cases made the Brier score worse (by about 0.007 with sigmoid, 0.016–0.020 with isotonic).

Run: `python main.py` (about 1 min on CPU)
