"""Day 005: a tiny neural network from scratch in NumPy (XOR and moons).

A 2-layer MLP (tanh hidden layer, sigmoid output) with hand-written forward
pass, backpropagation and full-batch gradient descent. No deep-learning
framework: only NumPy. It is trained on XOR (the classic problem a linear model
cannot solve) and on scikit-learn's noisy two-moons data, and compared with
logistic regression on the same moons split. Gradients are verified with a
numerical gradient check first.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


class TinyMLP:
    """Input -> tanh hidden layer -> sigmoid output, binary cross-entropy loss."""

    def __init__(self, n_in, n_hidden, seed=0):
        rng = np.random.default_rng(seed)
        # Xavier-style init keeps tanh activations out of saturation at the start.
        self.W1 = rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, 1 / np.sqrt(n_hidden), (n_hidden, 1))
        self.b2 = np.zeros(1)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, X):
        self.X = X
        self.h = np.tanh(X @ self.W1 + self.b1)
        self.p = 1 / (1 + np.exp(-(self.h @ self.W2 + self.b2)))
        return self.p.ravel()

    def loss(self, X, y):
        p = np.clip(self.forward(X), 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def backward(self, y):
        """Gradients of mean BCE w.r.t. all parameters (call after forward)."""
        n = len(y)
        dz2 = (self.p.ravel() - y)[:, None] / n          # sigmoid + BCE simplifies to p - y
        dW2 = self.h.T @ dz2
        db2 = dz2.sum(0)
        dz1 = (dz2 @ self.W2.T) * (1 - self.h ** 2)      # tanh' = 1 - tanh^2
        dW1 = self.X.T @ dz1
        db1 = dz1.sum(0)
        return [dW1, db1, dW2, db2]

    def fit(self, X, y, lr=0.5, epochs=3000):
        history = []
        for _ in range(epochs):
            history.append(self.loss(X, y))
            for p, g in zip(self.params(), self.backward(y)):
                p -= lr * g                              # in-place update
        return history

    def predict(self, X):
        return (self.forward(X) > 0.5).astype(int)


def grad_check(seed=1):
    """Max relative error between backprop and central-difference gradients."""
    rng = np.random.default_rng(seed)
    X, y = rng.normal(size=(8, 2)), rng.integers(0, 2, 8).astype(float)
    net = TinyMLP(2, 5, seed=seed)
    net.loss(X, y)
    analytic = net.backward(y)
    worst, eps = 0.0, 1e-6
    for p, g in zip(net.params(), analytic):
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = p[i]
            p[i] = old + eps; lp = net.loss(X, y)
            p[i] = old - eps; lm = net.loss(X, y)
            p[i] = old
            num = (lp - lm) / (2 * eps)
            worst = max(worst, abs(num - g[i]) / max(1e-8, abs(num) + abs(g[i])))
    return worst


def plot_boundary(ax, model_fn, X, y, title):
    xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - .5, X[:, 0].max() + .5, 300),
                         np.linspace(X[:, 1].min() - .5, X[:, 1].max() + .5, 300))
    zz = model_fn(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=20, cmap="RdBu_r", alpha=0.6)
    ax.contour(xx, yy, zz, levels=[0.5], colors="k", linewidths=1)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu_r", edgecolors="k", s=18)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])


if __name__ == "__main__":
    err = grad_check()
    print(f"Gradient check: max relative error = {err:.2e}")

    # --- XOR: 4 points, not linearly separable ---
    X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    y_xor = np.array([0, 1, 1, 0], float)
    xor_net = TinyMLP(2, 4, seed=0)
    xor_hist = xor_net.fit(X_xor, y_xor, lr=0.5, epochs=3000)
    xor_acc = (xor_net.predict(X_xor) == y_xor).mean()
    lr_xor = LogisticRegression().fit(X_xor, y_xor)
    lr_xor_acc = lr_xor.score(X_xor, y_xor)
    print(f"XOR: MLP acc {xor_acc:.2f}, final loss {xor_hist[-1]:.4f}, "
          f"outputs {np.round(xor_net.forward(X_xor), 3)}; logistic acc {lr_xor_acc:.2f}")

    # --- Moons: 1,000 noisy points, 70/30 split ---
    X, y = make_moons(n_samples=1000, noise=0.25, random_state=0)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    results = {}
    nets = {}
    for h in [2, 8, 32]:
        net = TinyMLP(2, h, seed=0)
        hist = net.fit(X_tr, y_tr.astype(float), lr=0.5, epochs=3000)
        results[h] = ((net.predict(X_tr) == y_tr).mean(), (net.predict(X_te) == y_te).mean(), hist)
        nets[h] = net
        print(f"Moons MLP hidden={h:>2}: train {results[h][0]:.3f}, test {results[h][1]:.3f}, "
              f"final loss {hist[-1]:.4f}")
    logreg = LogisticRegression().fit(X_tr, y_tr)
    lr_tr, lr_te = logreg.score(X_tr, y_tr), logreg.score(X_te, y_te)
    print(f"Moons logistic regression: train {lr_tr:.3f}, test {lr_te:.3f}")

    # --- Figure ---
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    plot_boundary(axes[0], xor_net.forward, X_xor, y_xor, f"XOR, MLP (4 hidden): acc {xor_acc:.2f}")
    plot_boundary(axes[1], lambda Z: logreg.predict_proba(Z)[:, 1], X_te, y_te,
                  f"Moons, logistic regression: test {lr_te:.3f}")
    plot_boundary(axes[2], nets[8].forward, X_te, y_te, f"Moons, MLP (8 hidden): test {results[8][1]:.3f}")
    for h in results:
        axes[3].plot(results[h][2], label=f"{h} hidden")
    axes[3].plot(xor_hist, "k--", label="XOR (4 hidden)")
    axes[3].set_yscale("log"); axes[3].set_xlabel("epoch"); axes[3].set_ylabel("BCE loss")
    axes[3].set_title("Training loss (full-batch GD, lr 0.5)", fontsize=10); axes[3].legend(fontsize=8)
    fig.suptitle("Day 005: 2-layer MLP written from scratch in NumPy", fontsize=12)
    fig.tight_layout()
    fig.savefig("result.png", dpi=120)
    print("Saved result.png")
