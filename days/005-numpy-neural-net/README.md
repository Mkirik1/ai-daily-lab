# Day 005: Tiny neural network from scratch in NumPy

**Question:** can a 2-layer MLP with hand-written backprop (NumPy only) solve XOR and the two-moons problem, where a linear model fails?

**Data:** the 4 XOR points, and scikit-learn `make_moons` (1,000 points, noise 0.25), 70/30 stratified split.
Model: tanh hidden layer + sigmoid output, binary cross-entropy, full-batch gradient descent (lr 0.5, 3,000 epochs).
Backprop gradients match a numerical gradient check (max relative error 2.3e-07).

| Task | Model | Train acc | Test acc |
|---|---|---|---|
| XOR | Logistic regression | 0.50 | – |
| XOR | **MLP, 4 hidden** | **1.00** (loss 0.0013) | – |
| Moons | Logistic regression | 0.853 | 0.847 |
| Moons | MLP, 2 hidden | 0.849 | 0.857 |
| Moons | MLP, 8 hidden | 0.936 | 0.940 |
| Moons | **MLP, 32 hidden** | 0.940 | **0.943** |

![result](result.png)

**Takeaway:** about 60 lines of NumPy are enough for a working neural net: one hidden layer bends the decision boundary and beats logistic regression by ~9 points on moons.
With only 2 hidden units the net stays almost linear; going from 8 to 32 units adds little, because the remaining errors are the noisy overlapping points.

Run: `python main.py`
