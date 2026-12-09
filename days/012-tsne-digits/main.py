"""Day 012: 2D views of handwritten digits - PCA vs t-SNE (UMAP if installed).

We project the 64-dim scikit-learn digits into 2D with several methods and ask
how well each 2D map keeps the structure of the data:
  * kNN accuracy (k=5, 5-fold CV) measured *in the 2D embedding* - do classes
    form separable clusters?
  * trustworthiness (k=10) - are 2D neighbours also neighbours in 64-dim space?
t-SNE is run at three perplexities to show how that knob changes the picture.
UMAP is used only if the `umap-learn` package happens to be installed.
"""
import time

import matplotlib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 12

X, y = load_digits(return_X_y=True)
X = StandardScaler().fit_transform(X)

# Methods to compare: name -> function returning a 2D embedding
methods = {
    "PCA": lambda: PCA(n_components=2, random_state=SEED).fit_transform(X),
}
for perp in (5, 30, 50):
    methods[f"t-SNE (perplexity {perp})"] = (
        lambda p=perp: TSNE(n_components=2, perplexity=p, init="pca",
                            random_state=SEED).fit_transform(X)
    )
try:  # optional: UMAP only if already available
    import umap

    methods["UMAP"] = lambda: umap.UMAP(random_state=SEED).fit_transform(X)
except ImportError:
    print("umap-learn not installed - comparing PCA and t-SNE only")

knn = KNeighborsClassifier(n_neighbors=5)
results = {}
for name, fn in methods.items():
    t0 = time.perf_counter()
    emb = fn()
    secs = time.perf_counter() - t0
    acc = cross_val_score(knn, emb, y, cv=5).mean()
    trust = trustworthiness(X, emb, n_neighbors=10)
    results[name] = (emb, acc, trust, secs)
    print(f"{name:24s} kNN acc={acc:.3f}  trust={trust:.3f}  time={secs:.2f}s")

# Reference: kNN in the original 64-dim space
acc_full = cross_val_score(knn, X, y, cv=5).mean()
print(f"{'Original 64-dim':24s} kNN acc={acc_full:.3f}")

# Plot: one scatter per method, coloured by digit label
n = len(results)
fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.4))
for ax, (name, (emb, acc, trust, secs)) in zip(axes, results.items()):
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=y, cmap="tab10", s=4, alpha=0.8)
    # label each cluster at its median position
    for d in range(10):
        cx, cy = np.median(emb[y == d], axis=0)
        ax.text(cx, cy, str(d), fontsize=12, weight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", alpha=0.7, lw=0))
    ax.set_title(f"{name}\nkNN {acc:.3f} | trust {trust:.3f}", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle(f"Digits in 2D (64-dim kNN reference: {acc_full:.3f})")
fig.tight_layout()
fig.savefig("result.png", dpi=120)
print("saved result.png")
