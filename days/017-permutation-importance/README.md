# Day 017: Feature importance — MDI vs permutation, plus local explanations

**Question:** do a random forest's built-in importances tell the truth, and can we explain single predictions without extra libraries?

**Data:** synthetic binary task, 3,000 rows, 70/30 split. `y = 1` if `3·x0 + 2·x1 + 1·x2 + 0.5·x3 + noise > 0`.
Extra columns with no signal of their own: two Gaussian noise features, a high-cardinality `random_id` (0..999),
and `x0_copy = x0 + small noise`. Model: random forest, 300 trees (test accuracy 0.920).

| Feature | True weight | MDI (train) | Permutation (train) | Permutation (test) |
|---|---|---|---|---|
| x0 | 3 | 0.298 | 0.283 | **0.243** ± 0.010 |
| x1 | 2 | 0.221 | 0.207 | 0.162 ± 0.012 |
| x2 | 1 | 0.092 | 0.080 | 0.052 ± 0.006 |
| x3 | 0.5 | 0.049 | 0.019 | 0.010 ± 0.003 |
| noise_a | 0 | 0.039 | 0.004 | 0.001 ± 0.002 |
| noise_b | 0 | 0.040 | 0.005 | −0.001 ± 0.002 |
| random_id | 0 | 0.037 | 0.005 | 0.002 ± 0.002 |
| x0_copy | (copy of x0) | 0.224 | 0.047 | 0.035 ± 0.006 |

Dropping `x0_copy` and retraining: test accuracy 0.926, permutation importance of `x0` rises from 0.243 to 0.322.

Local (SHAP-style) attributions — replace one feature with 100 background rows and measure the change in P(y=1):
the borderline sample (P = 0.503) is pushed up by x1 (+0.339) and x3 (+0.136) and pulled down by x0 (−0.228).

![result](result.png)

**Takeaway:** MDI gives the pure-noise columns ~0.04 each — as much as the real feature x3 — and hands the x0 copy 0.224,
while test-set permutation importance puts every noise feature at ~0 and ranks the true features in the right order.
Correlated features split credit, so a low permutation score means "replaceable", not "useless".

Run: `python main.py` (about 15 s on CPU)
