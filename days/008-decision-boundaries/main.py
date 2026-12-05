"""Day 008: Decision boundaries of 5 classifiers on toy data.

Five classic scikit-learn classifiers are trained on three synthetic 2-D
datasets (moons, concentric circles, linearly separable blobs). For every
(model, dataset) pair we report test accuracy and draw the learned decision
surface, so you can *see* the inductive bias of each model.
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_circles, make_classification, make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 0


def make_datasets():
    """Three 2-D binary problems with different shapes of class boundary."""
    X_lin, y_lin = make_classification(
        n_samples=400, n_features=2, n_redundant=0, n_informative=2,
        n_clusters_per_class=1, class_sep=1.2, flip_y=0.03, random_state=SEED,
    )
    return {
        "Moons": make_moons(n_samples=400, noise=0.3, random_state=SEED),
        "Circles": make_circles(n_samples=400, noise=0.2, factor=0.5, random_state=SEED),
        "Linear": (X_lin, y_lin),
    }


def make_models():
    """Every model gets the same scaler so the comparison is fair."""
    def scaled(m):
        return make_pipeline(StandardScaler(), m)

    return {
        "Logistic reg.": scaled(LogisticRegression()),
        "k-NN (k=15)": scaled(KNeighborsClassifier(n_neighbors=15)),
        "SVM (RBF)": scaled(SVC(C=1.0, gamma=1.0)),
        "Decision tree (d=5)": scaled(DecisionTreeClassifier(max_depth=5, random_state=SEED)),
        "Random forest": scaled(RandomForestClassifier(n_estimators=200, max_depth=6, random_state=SEED)),
    }


def main():
    datasets = make_datasets()
    models = make_models()
    cm_pts = ListedColormap(["#c0392b", "#1f5fa8"])

    fig, axes = plt.subplots(len(datasets), len(models), figsize=(3.2 * len(models), 3.2 * len(datasets)))
    results = {}  # (model, dataset) -> accuracy

    for r, (dname, (X, y)) in enumerate(datasets.items()):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
        # Grid that covers the data with a margin, for drawing the boundary.
        pad = 0.6
        xx, yy = np.meshgrid(
            np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 250),
            np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 250),
        )
        grid = np.c_[xx.ravel(), yy.ravel()]

        for c, (mname, model) in enumerate(models.items()):
            t0 = time.perf_counter()
            model.fit(X_tr, y_tr)
            acc = model.score(X_te, y_te)
            elapsed = time.perf_counter() - t0
            results[(mname, dname)] = acc
            print(f"{dname:8s} | {mname:20s} | acc={acc:.3f} | {elapsed * 1000:6.1f} ms")

            # Probability of class 1 gives a soft surface; the 0.5 contour is the boundary.
            zz = model.predict_proba(grid)[:, 1].reshape(xx.shape) if hasattr(model, "predict_proba") \
                else model.predict(grid).reshape(xx.shape)
            ax = axes[r, c]
            ax.contourf(xx, yy, zz, levels=20, cmap="RdBu", alpha=0.35, vmin=0, vmax=1)
            ax.contour(xx, yy, zz, levels=[0.5], colors="k", linewidths=1)
            ax.scatter(X_tr[:, 0], X_tr[:, 1], c=y_tr, cmap=cm_pts, s=10, edgecolors="none")
            ax.scatter(X_te[:, 0], X_te[:, 1], c=y_te, cmap=cm_pts, s=14, edgecolors="k", linewidths=0.5)
            ax.text(0.97, 0.04, f"{acc:.2f}", transform=ax.transAxes, ha="right",
                    fontsize=11, fontweight="bold", bbox=dict(fc="white", alpha=0.8, ec="none"))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(mname, fontsize=11)
            if c == 0:
                ax.set_ylabel(dname, fontsize=12)

    fig.suptitle("Decision boundaries (test accuracy in the corner; outlined points = test set)", fontsize=13)
    fig.tight_layout()
    fig.savefig("result.png", dpi=110)

    # Mean accuracy across the three datasets: a crude "all-rounder" score.
    print("\nMean accuracy over datasets:")
    for mname in models:
        mean = np.mean([results[(mname, d)] for d in datasets])
        print(f"  {mname:20s} {mean:.3f}")
    print("Saved result.png")


if __name__ == "__main__":
    main()
