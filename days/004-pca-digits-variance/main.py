"""Day 004: PCA on handwritten digits - how many components keep 95% variance?

Fits PCA on the 8x8 scikit-learn digits (64 pixels), finds how many components
are needed for 80/90/95/99% of the variance, and checks what that does to
reconstruction error and to a downstream logistic-regression classifier.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

# Full PCA on training pixels (no scaling: all pixels share the same 0..16 range).
pca_full = PCA().fit(X_tr)
cum = np.cumsum(pca_full.explained_variance_ratio_)

targets = [0.80, 0.90, 0.95, 0.99]
n_for = {t: int(np.searchsorted(cum, t) + 1) for t in targets}


def evaluate(n):
    """Reconstruction RMSE on test pixels and test accuracy of PCA(n) + logreg."""
    pca = PCA(n_components=n).fit(X_tr)
    rec = pca.inverse_transform(pca.transform(X_te))
    rmse = float(np.sqrt(np.mean((rec - X_te) ** 2)))
    clf = make_pipeline(PCA(n_components=n), StandardScaler(),
                        LogisticRegression(max_iter=5000))
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    fit_t = time.perf_counter() - t0
    acc = clf.score(X_te, y_te)
    return rmse, acc, fit_t


rows = []
for t in targets:
    n = n_for[t]
    rmse, acc, ft = evaluate(n)
    rows.append((f"{int(t*100)}%", n, rmse, acc, ft))
rmse, acc, ft = evaluate(64)
rows.append(("100% (all pixels)", 64, rmse, acc, ft))

print(f"{'Variance':>18} {'n':>4} {'RMSE':>6} {'Acc':>7} {'Fit s':>6}")
for name, n, r, a, f in rows:
    print(f"{name:>18} {n:>4} {r:6.2f} {a:7.2%} {f:6.2f}")

# Accuracy curve over number of components.
ns = [1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50, 64]
accs = [evaluate(n)[1] for n in ns]

# ---------- figure ----------
fig = plt.figure(figsize=(14, 8))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])

ax = fig.add_subplot(gs[0, 0])
ax.plot(np.arange(1, 65), cum, color="#2f6db5")
for t in targets:
    ax.axhline(t, color="grey", lw=0.6, ls="--")
    ax.plot(n_for[t], cum[n_for[t] - 1], "o", color="#d0542c")
    ax.annotate(f"{int(t*100)}% → {n_for[t]}", (n_for[t], cum[n_for[t] - 1]),
                textcoords="offset points", xytext=(6, -12), fontsize=9)
ax.set(xlabel="Components", ylabel="Cumulative explained variance",
       title="Explained variance", ylim=(0, 1.02))

ax = fig.add_subplot(gs[0, 1])
ax.plot(ns, accs, "o-", color="#2f6db5")
ax.axvline(n_for[0.95], color="#d0542c", ls="--", lw=1, label=f"95% var ({n_for[0.95]})")
ax.set(xlabel="Components", ylabel="Test accuracy", title="PCA + logistic regression")
ax.legend()

ax = fig.add_subplot(gs[0, 2])
Z = PCA(n_components=2).fit(X_tr).transform(X_te)
sc = ax.scatter(Z[:, 0], Z[:, 1], c=y_te, cmap="tab10", s=8)
ax.set(title="Test digits in the first 2 components", xlabel="PC1", ylabel="PC2")
fig.colorbar(sc, ax=ax, ticks=range(10))

# Reconstructions of a few test digits at different n.
sub = gs[1, :].subgridspec(1, 1)[0]
ax = fig.add_subplot(sub)
show_n = [2, n_for[0.80], n_for[0.90], n_for[0.95], 64]
idx = [0, 1, 2, 3, 4, 5]
tiles = []
for n in show_n:
    p = PCA(n_components=n).fit(X_tr)
    rec = p.inverse_transform(p.transform(X_te[idx]))
    tiles.append(np.hstack([np.pad(r.reshape(8, 8), 1) for r in rec]))
ax.imshow(np.vstack(tiles), cmap="gray_r", vmin=0, vmax=16)
ax.set_yticks([5 + 10 * i for i in range(len(show_n))])
ax.set_yticklabels([f"n={n}" for n in show_n])
ax.set_xticks([])
ax.set_title("Reconstructions of test digits (bottom row = original)")

fig.suptitle("Day 004: PCA on 8x8 digits", fontsize=14)
fig.tight_layout()
fig.savefig("result.png", dpi=120)
print("saved result.png")
