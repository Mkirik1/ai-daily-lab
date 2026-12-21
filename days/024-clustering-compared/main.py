"""Day 024: Clustering compared - k-means, DBSCAN, agglomerative.

Five synthetic 2-D datasets, each built to stress a different assumption:
  - blobs:       round, equal-size clusters (k-means' home turf)
  - anisotropic: blobs stretched by a linear transform (not round)
  - varied:      blobs with very different spreads
  - moons:       two interleaving half-circles (non-convex)
  - circles:     one ring inside another (non-convex, nested)

Each method gets the true number of clusters where it needs one (k-means,
agglomerative). DBSCAN instead gets eps chosen by a simple, label-free rule:
the 90th percentile of the distance to the k-th nearest neighbour (k = min_samples).
We score with the Adjusted Rand Index (ARI: 1 = perfect, ~0 = random) and
report wall-clock time.
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SEED = 0
N = 1500
MIN_SAMPLES = 10


def make_datasets():
    """Return {name: (X, y, n_clusters)} with standardised features."""
    rng = np.random.RandomState(SEED)
    data = {}
    X, y = make_blobs(N, centers=3, cluster_std=1.0, random_state=170)
    data["blobs"] = (X, y)
    X, y = make_blobs(N, centers=3, random_state=170)
    data["anisotropic"] = (X @ np.array([[0.6, -0.64], [-0.41, 0.85]]), y)
    X, y = make_blobs(N, centers=3, cluster_std=[1.0, 2.5, 0.5], random_state=170)
    data["varied"] = (X, y)
    X, y = make_moons(N, noise=0.06, random_state=SEED)
    data["moons"] = (X, y)
    X, y = make_circles(N, factor=0.5, noise=0.05, random_state=SEED)
    data["circles"] = (X, y)
    out = {}
    for name, (X, y) in data.items():
        X = StandardScaler().fit_transform(X + rng.normal(0, 1e-6, X.shape))
        out[name] = (X, y, len(np.unique(y)))
    return out


def dbscan_eps(X, k=MIN_SAMPLES, q=90):
    """Label-free eps heuristic: a high percentile of k-NN distances."""
    dist, _ = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
    return float(np.percentile(dist[:, -1], q))


def methods(X, k):
    return {
        "k-means": KMeans(n_clusters=k, n_init=10, random_state=SEED),
        "Agglomerative (Ward)": AgglomerativeClustering(n_clusters=k, linkage="ward"),
        "Agglomerative (single)": AgglomerativeClustering(n_clusters=k, linkage="single"),
        "DBSCAN": DBSCAN(eps=dbscan_eps(X), min_samples=MIN_SAMPLES),
    }


def main():
    datasets = make_datasets()
    method_names = list(methods(*[datasets["blobs"][0], 3]).keys())
    results = {}  # (dataset, method) -> (labels, ari, seconds)
    for dname, (X, y, k) in datasets.items():
        for mname, model in methods(X, k).items():
            t0 = time.perf_counter()
            labels = model.fit_predict(X)
            dt = time.perf_counter() - t0
            results[(dname, mname)] = (labels, adjusted_rand_score(y, labels), dt)

    # ---- print table ----
    header = f"{'method':<24}" + "".join(f"{d:>12}" for d in datasets) + f"{'mean':>8}{'time s':>8}"
    print(header)
    for m in method_names:
        aris = [results[(d, m)][1] for d in datasets]
        t = sum(results[(d, m)][2] for d in datasets)
        print(f"{m:<24}" + "".join(f"{a:>12.3f}" for a in aris) + f"{np.mean(aris):>8.3f}{t:>8.2f}")
    for d in datasets:
        lab = results[(d, "DBSCAN")][0]
        n_cl = len(set(lab)) - (1 if -1 in lab else 0)
        print(f"DBSCAN on {d}: {n_cl} clusters, {np.mean(lab == -1):.1%} noise")

    # ---- plot grid: rows = methods, cols = datasets ----
    fig, axes = plt.subplots(len(method_names), len(datasets), figsize=(3.2 * len(datasets), 3.0 * len(method_names)))
    palette = np.array(["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C"])
    for i, m in enumerate(method_names):
        for j, d in enumerate(datasets):
            ax = axes[i, j]
            X = datasets[d][0]
            labels, ari, _ = results[(d, m)]
            colors = np.where(labels < 0, "#d0d0d0", palette[np.clip(labels, 0, None) % len(palette)])
            ax.scatter(X[:, 0], X[:, 1], c=colors, s=4)
            ax.set_xticks([]); ax.set_yticks([])
            ax.text(0.97, 0.03, f"ARI {ari:.2f}", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=10, bbox=dict(fc="white", ec="none", alpha=0.8))
            if i == 0:
                ax.set_title(d, fontsize=12)
            if j == 0:
                ax.set_ylabel(m, fontsize=11)
    fig.suptitle("Clustering compared (grey = DBSCAN noise)", fontsize=14)
    fig.tight_layout()
    fig.savefig("result.png", dpi=110)
    print("saved result.png")


if __name__ == "__main__":
    main()
