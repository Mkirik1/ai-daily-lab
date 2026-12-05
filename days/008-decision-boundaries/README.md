# Day 008: Decision boundaries of 5 classifiers on toy data

**Question:** what shape of boundary does each classic classifier actually learn, and when does that shape cost accuracy?

**Data:** three synthetic 2-D problems from scikit-learn (400 points each): `make_moons` (noise 0.3), `make_circles` (noise 0.2), and a near-linear `make_classification`; 70/30 stratified split, all features standardised.

| Model | Moons | Circles | Linear | Mean |
|---|---|---|---|---|
| Logistic regression | 0.900 | 0.408 | 0.875 | 0.728 |
| k-NN (k=15) | 0.892 | 0.892 | **0.933** | 0.906 |
| **SVM (RBF)** | **0.908** | **0.908** | 0.925 | **0.914** |
| Decision tree (depth 5) | 0.842 | 0.858 | 0.908 | 0.869 |
| Random forest (200 trees) | 0.892 | **0.908** | 0.917 | 0.906 |

![result](result.png)

**Takeaway:** the RBF SVM is the best all-rounder because its smooth boundary bends to any of the three shapes, while logistic regression collapses to chance (0.41) on circles since a straight line cannot enclose a ring.
Trees and forests can only cut along the axes, which shows up as blocky boxes; the forest smooths them out but is ~50× slower to train than the rest here (≈0.2 s vs ≈4 ms).

Run: `python main.py`
