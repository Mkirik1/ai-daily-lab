# Day 004: PCA on handwritten digits

**Question:** the 8×8 digits have 64 pixels — how many principal components keep 95% of the variance, and what do we lose by dropping the rest?

**Data:** scikit-learn `load_digits` (1,797 images, 64 pixels each), 70/30 stratified split. PCA is fit on the training set only.
Downstream model: PCA → StandardScaler → logistic regression; RMSE is pixel reconstruction error on the test set (pixel range 0–16).

| Variance kept | Components | Reconstruction RMSE | Test accuracy |
|---|---|---|---|
| 80% | 13 | 1.95 | 93.9% |
| 90% | 21 | 1.39 | 95.0% |
| **95%** | **28** | **1.00** | **96.1%** |
| 99% | 41 | 0.44 | 96.5% |
| 100% (all pixels) | 64 | 0.00 | 96.5% |

![result](result.png)

**Takeaway:** 28 of 64 components keep 95% of the variance and lose only 0.4 pp of accuracy; at 41 components (99%) the classifier is as good as on raw pixels.
Already 13 components give readable digits — most of the remaining variance is stroke-thickness detail the classifier does not need.

Run: `python main.py`
