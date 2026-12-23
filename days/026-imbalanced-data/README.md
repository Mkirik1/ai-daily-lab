# Day 026: Imbalanced data: class weights vs oversampling, PR curves

**Question:** when only ~2 % of samples are positive (faults, fraud, defects), does rebalancing the training data actually help, or is it enough to train normally and move the decision threshold?

**Data:** scikit-learn `make_classification`, 30,000 samples, 20 features, 2.5 % positives, 1 % label noise; 52.5 / 17.5 / 30 % stratified train / validation / test split. Model: `HistGradientBoostingClassifier` (200 iterations) in every case. The threshold is tuned for best F1 on the validation split; all numbers below are on the test split. SMOTE is implemented in NumPy (interpolation between 5 nearest minority neighbours).

| Method | PR-AUC | F1 @ 0.5 (P / R) | Tuned threshold | F1 @ tuned (P / R) |
|---|---|---|---|---|
| Plain model | 0.465 | 0.359 (0.84 / 0.23) | 0.20 | **0.472** (0.56 / 0.41) |
| `class_weight='balanced'` | 0.401 | 0.283 (0.18 / 0.69) | 0.74 | 0.396 (0.35 / 0.46) |
| Random oversampling | **0.476** | **0.461** (0.66 / 0.35) | 0.28 | 0.471 (0.49 / 0.46) |
| SMOTE (k=5) | 0.424 | 0.383 (0.31 / 0.51) | 0.61 | 0.416 (0.38 / 0.46) |

Random baseline PR-AUC = 0.025 (the positive rate).

![result](result.png)

**Takeaway:** rebalancing mostly just shifts where the 0.5 threshold lands on the PR curve; once the threshold is tuned on validation data, the plain model ties the best rebalanced one (F1 0.47), while class weights and SMOTE actually lower PR-AUC here. Judge imbalanced models by PR-AUC and tune the threshold first; resample only if it measurably helps.

Run: `python main.py`
