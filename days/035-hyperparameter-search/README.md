# Day 035: Hyperparameter search — grid vs random vs successive halving

**Question:** how much compute do smarter search strategies save when tuning an RBF SVM, and do they find an equally good model?

**Data:** scikit-learn `load_digits` (1,797 images, 10 classes), 70/30 stratified split. Pipeline `StandardScaler → SVC(rbf)`, tuning `C ∈ [1e-2, 1e3]` and `gamma ∈ [1e-5, 1]` (log scale), 3-fold stratified CV on the training split.

| Method | Configs | Fits | Time | Best CV acc | Test acc | Chosen C / gamma |
|---|---|---|---|---|---|---|
| Grid (8×8) | 64 | 192 | 7.04 s | 0.9809 | 0.9796 | 37.3 / 0.0072 |
| Random (24 draws) | 24 | 72 | 2.67 s | 0.9801 | 0.9796 | 782 / 0.0125 |
| **Halving grid** | 64 | 282* | **1.12 s** | 0.9593† | 0.9796 | 7.2 / 0.0072 |
| Halving random (64) | 64 | 282* | 1.13 s | 0.9611† | 0.9796 | 2.32 / 0.0127 |

\* Halving runs more fits, but most use a small subset of the training samples, so they are much cheaper.
† Halving reports the CV score of its last round, which still uses only part of the data, so it is not directly comparable.

![result](result.png)

**Takeaway:** all four searches reach the same test accuracy (0.980), because the good region (gamma ≈ 1e-3–1e-2, C ≥ 1) is a wide plateau.
Successive halving got there about 6× faster than the full grid, and random search matched the grid with about a third of the fits.

Run: `python main.py`
