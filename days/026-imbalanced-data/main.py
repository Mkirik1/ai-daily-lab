"""Day 026: Imbalanced data - class weights vs oversampling, PR curves.

A rare-event classifier (2 % positives, e.g. machine faults) - gradient-boosted
trees - is trained four ways:
  1. plain model, no rebalancing
  2. class_weight="balanced"
  3. random oversampling of the minority class
  4. SMOTE (implemented here in NumPy: interpolate between minority neighbours)
For each we report threshold-free PR-AUC and F1 / precision / recall at the
default 0.5 threshold and at a threshold tuned on a validation split.
"""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             f1_score, precision_score, recall_score)

SEED = 0
rng = np.random.default_rng(SEED)

# ---- data: 30k samples, 2 % positives, some label noise and class overlap
X, y = make_classification(n_samples=30000, n_features=20, n_informative=6,
                           n_redundant=4, weights=[0.98], flip_y=0.01,
                           class_sep=1.0, random_state=SEED)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.25, stratify=y_tr, random_state=SEED)
print(f"train {len(y_tr)} ({y_tr.mean():.2%} pos), val {len(y_va)}, test {len(y_te)} ({y_te.mean():.2%} pos)")


def random_oversample(X, y):
    """Duplicate minority rows (with replacement) until classes are balanced."""
    pos = np.flatnonzero(y == 1)
    extra = rng.choice(pos, size=(y == 0).sum() - len(pos), replace=True)
    idx = np.concatenate([np.arange(len(y)), extra])
    return X[idx], y[idx]


def smote(X, y, k=5):
    """Minimal SMOTE: new point = minority point + u * (random minority neighbour - point)."""
    Xp = X[y == 1]
    n_new = (y == 0).sum() - len(Xp)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Xp)
    _, neigh = nn.kneighbors(Xp)               # column 0 is the point itself
    base = rng.integers(0, len(Xp), n_new)
    other = neigh[base, rng.integers(1, k + 1, n_new)]
    u = rng.random((n_new, 1))
    X_new = Xp[base] + u * (Xp[other] - Xp[base])
    return np.vstack([X, X_new]), np.concatenate([y, np.ones(n_new, int)])


def make_model(**kw):
    # gradient-boosted trees: a strong default for tabular data, captures non-linear clusters
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=SEED, **kw)


methods = {
    "Plain model": (lambda X, y: (X, y), {}),
    "class_weight='balanced'": (lambda X, y: (X, y), {"class_weight": "balanced"}),
    "Random oversampling": (random_oversample, {}),
    "SMOTE (k=5)": (smote, {}),
}

rows, curves = [], {}
for name, (resample, kw) in methods.items():
    t0 = time.time()
    Xr, yr = resample(X_tr, y_tr)
    model = make_model(**kw).fit(Xr, yr)
    # tune the decision threshold for best F1 on the untouched validation split
    p_va = model.predict_proba(X_va)[:, 1]
    pr, rc, th = precision_recall_curve(y_va, p_va)
    f1s = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    best_t = th[np.argmax(f1s)]
    p_te = model.predict_proba(X_te)[:, 1]
    r = {"name": name, "ap": average_precision_score(y_te, p_te), "t": best_t,
         "sec": time.time() - t0}
    for tag, t in [("05", 0.5), ("tuned", best_t)]:
        pred = (p_te >= t).astype(int)
        r[f"f1_{tag}"] = f1_score(y_te, pred)
        r[f"p_{tag}"] = precision_score(y_te, pred, zero_division=0)
        r[f"r_{tag}"] = recall_score(y_te, pred)
    rows.append(r)
    curves[name] = precision_recall_curve(y_te, p_te)
    print(f"{name:28s} PR-AUC {r['ap']:.3f} | @0.5 P {r['p_05']:.3f} R {r['r_05']:.3f} F1 {r['f1_05']:.3f}"
          f" | @{best_t:.3f} P {r['p_tuned']:.3f} R {r['r_tuned']:.3f} F1 {r['f1_tuned']:.3f} | {r['sec']:.2f}s")

# ---- plot: PR curves + F1 at default vs tuned threshold
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]
for (name, (pr, rc, _)), c, r in zip(curves.items(), colors, rows):
    ax[0].plot(rc, pr, color=c, lw=1.8, label=f"{name} (AP {r['ap']:.3f})")
    ax[0].scatter(r["r_05"], r["p_05"], color=c, marker="o", s=50, edgecolor="k", zorder=3)
    ax[0].scatter(r["r_tuned"], r["p_tuned"], color=c, marker="*", s=160, edgecolor="k", zorder=3)
ax[0].axhline(y_te.mean(), color="gray", ls=":", label=f"random ({y_te.mean():.3f})")
ax[0].set(xlabel="Recall", ylabel="Precision", title="Test PR curves (o = threshold 0.5, * = tuned)",
          xlim=(0, 1), ylim=(0, 1.02))
ax[0].legend(fontsize=8, loc="upper right")

x = np.arange(len(rows))
ax[1].bar(x - 0.2, [r["f1_05"] for r in rows], 0.4, label="threshold 0.5", color="#bbbbbb")
ax[1].bar(x + 0.2, [r["f1_tuned"] for r in rows], 0.4, label="threshold tuned on validation", color="#4c72b0")
for i, r in enumerate(rows):
    ax[1].text(i - 0.2, r["f1_05"] + 0.01, f"{r['f1_05']:.2f}", ha="center", fontsize=8)
    ax[1].text(i + 0.2, r["f1_tuned"] + 0.01, f"{r['f1_tuned']:.2f}", ha="center", fontsize=8)
ax[1].set_xticks(x, [r["name"].replace(" ", "\n", 1) for r in rows], fontsize=8)
ax[1].set(ylabel="Test F1 (positive class)", title="F1: rebalancing vs just moving the threshold", ylim=(0, 1))
ax[1].legend(fontsize=8)
fig.suptitle("Day 026 - imbalanced data (2 % positives)")
fig.tight_layout()
fig.savefig("result.png", dpi=120)
print("saved result.png")
