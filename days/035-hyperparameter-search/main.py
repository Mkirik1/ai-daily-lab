"""Day 035: hyperparameter search - grid vs random vs successive halving.

Task: tune an RBF SVM (C, gamma) on scikit-learn's digits dataset.
All four searches use the same 3-fold stratified CV on the training split:

    * Grid search          - 8 x 8 log-spaced grid (64 configs, full data)
    * Random search        - 24 draws from log-uniform C, gamma (full data)
    * Halving grid search  - same 64-config grid, successive halving on samples
    * Halving random search- 64 random draws, successive halving on samples

For each we report: configs tried, total fits, wall time, best CV accuracy
and held-out test accuracy of the refit best model.
Saves result.png: the CV-accuracy landscape with each method's tried points,
and a time vs test-accuracy bar chart.
"""
import time

import matplotlib
import numpy as np
from scipy.stats import loguniform
from sklearn.datasets import load_digits
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import (GridSearchCV, HalvingGridSearchCV,
                                     HalvingRandomSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 35
X, y = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y,
                                          random_state=SEED)

model = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
C_grid = np.logspace(-2, 3, 8)
g_grid = np.logspace(-5, 0, 8)
grid = {"svc__C": C_grid, "svc__gamma": g_grid}
dists = {"svc__C": loguniform(1e-2, 1e3), "svc__gamma": loguniform(1e-5, 1)}

searches = {
    "Grid": GridSearchCV(model, grid, cv=cv, n_jobs=1),
    "Random (24)": RandomizedSearchCV(model, dists, n_iter=24, cv=cv,
                                      random_state=SEED, n_jobs=1),
    "Halving grid": HalvingGridSearchCV(model, grid, cv=cv, factor=3,
                                        random_state=SEED, n_jobs=1),
    "Halving random": HalvingRandomSearchCV(model, dists, n_candidates=64,
                                            cv=cv, factor=3,
                                            random_state=SEED, n_jobs=1),
}

rows = []
for name, s in searches.items():
    t0 = time.perf_counter()
    s.fit(X_tr, y_tr)
    dt = time.perf_counter() - t0
    res = s.cv_results_
    n_fits = len(res["params"]) * cv.get_n_splits()
    n_cfg = len({(p["svc__C"], p["svc__gamma"]) for p in res["params"]})
    test_acc = s.score(X_te, y_te)
    rows.append(dict(name=name, configs=n_cfg, fits=n_fits, time=dt,
                     cv=s.best_score_, test=test_acc,
                     C=s.best_params_["svc__C"], g=s.best_params_["svc__gamma"],
                     pts=np.array([[p["svc__C"], p["svc__gamma"]]
                                   for p in res["params"]])))

print(f"{'method':16s} {'cfgs':>5s} {'fits':>5s} {'time s':>7s} "
      f"{'best CV':>8s} {'test':>6s}   best C / gamma")
for r in rows:
    print(f"{r['name']:16s} {r['configs']:5d} {r['fits']:5d} {r['time']:7.2f} "
          f"{r['cv']:8.4f} {r['test']:6.4f}   {r['C']:.3g} / {r['g']:.3g}")

# ---------------------------------------------------------------- plot
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
land = searches["Grid"].cv_results_["mean_test_score"].reshape(len(C_grid),
                                                               len(g_grid))
ax = axes[0]
im = ax.imshow(land.T, origin="lower", cmap="viridis", aspect="auto",
               extent=[-2.36, 3.36, -5.36, 0.36])
fig.colorbar(im, ax=ax, label="3-fold CV accuracy")
ax.set(title="CV accuracy landscape (grid)", xlabel="log10 C",
       ylabel="log10 gamma")

ax = axes[1]
ax.imshow(land.T, origin="lower", cmap="Greys", aspect="auto", alpha=0.35,
          extent=[-2.36, 3.36, -5.36, 0.36])
for r, m, c in zip(rows[1:], ["o", "s", "^"], ["C1", "C2", "C3"]):
    ax.scatter(np.log10(r["pts"][:, 0]), np.log10(r["pts"][:, 1]), marker=m,
               s=22, color=c, alpha=0.7, label=r["name"])
    ax.scatter(np.log10(r["C"]), np.log10(r["g"]), marker="*", s=260,
               color=c, edgecolor="k")
ax.set(title="Points tried (star = chosen)", xlabel="log10 C",
       ylabel="log10 gamma", xlim=(-2.4, 3.4), ylim=(-5.4, 0.4))
ax.legend(fontsize=8, loc="lower left")

ax = axes[2]
names = [r["name"] for r in rows]
bars = ax.bar(names, [r["time"] for r in rows], color=["C0", "C1", "C2", "C3"])
for b, r in zip(bars, rows):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
            f"test {r['test']:.3f}\n{r['fits']} fits", ha="center",
            va="bottom", fontsize=8)
ax.set(title="Search wall time", ylabel="seconds",
       ylim=(0, max(r["time"] for r in rows) * 1.3))
ax.tick_params(axis="x", labelsize=8)
fig.tight_layout()
fig.savefig("result.png", dpi=120)
print("saved result.png")
