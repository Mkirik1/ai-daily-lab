# Day 001: Digits classifier shootout

**Question:** which classic model reads 8×8 handwritten digits best, and how fast?

**Data:** scikit-learn `load_digits` (1,797 images, 10 classes), 75/25 stratified split.

| Model | Test accuracy | Train + predict |
|---|---|---|
| Logistic regression | 0.978 | 0.04 s |
| **SVM (RBF)** | **0.980** | 0.04 s |
| Random forest (300 trees) | 0.969 | 0.79 s |

![result](result.png)

**Takeaway:** on small, clean image data a scaled SVM is both the most accurate and one of the fastest.
The forest is close but 20× slower here; most remaining errors are 8↔1 and 9↔3, which look alike at 8×8.

Run: `python main.py`
