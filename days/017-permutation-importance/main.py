"""Day 017: Feature importance - impurity (MDI) vs permutation importance,
plus SHAP-style local explanations by feature occlusion.

Synthetic binary task where the ground truth is known:
  y = 1  if  3*x0 + 2*x1 + 1*x2 + 0.5*x3 + noise > 0
Extra columns that carry NO signal of their own:
  noise_a, noise_b : Gaussian noise
  random_id        : high-cardinality integer (0..999), pure noise
  x0_copy          : x0 + small noise (correlated with the strongest feature)
A random forest is trained; we compare
  * MDI (impurity) importance from the trees (computed on train data),
  * permutation importance on the train set and on the held-out test set,
  * local attributions for single predictions: replace one feature by background
    values and measure the average drop in P(y=1) (a cheap SHAP-style estimate).
"""
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(17)
N = 3000

# ---------------------------------------------------------------- data
x = rng.normal(size=(N, 4))
logit = 3 * x[:, 0] + 2 * x[:, 1] + 1 * x[:, 2] + 0.5 * x[:, 3] + rng.normal(0, 1.0, N)
y = (logit > 0).astype(int)
X = np.column_stack([
    x,
    rng.normal(size=N),                    # noise_a
    rng.normal(size=N),                    # noise_b
    rng.integers(0, 1000, N),              # random_id (high cardinality)
    x[:, 0] + rng.normal(0, 0.3, N),       # x0_copy (correlated)
])
names = ["x0 (w=3)", "x1 (w=2)", "x2 (w=1)", "x3 (w=0.5)",
         "noise_a", "noise_b", "random_id", "x0_copy"]

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

model = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
model.fit(Xtr, ytr)
print(f"train acc {model.score(Xtr, ytr):.3f} | test acc {model.score(Xte, yte):.3f}")

# ---------------------------------------------------------------- global importances
mdi = model.feature_importances_
t0 = time.perf_counter()
perm_tr = permutation_importance(model, Xtr, ytr, n_repeats=10, random_state=0, n_jobs=-1)
perm_te = permutation_importance(model, Xte, yte, n_repeats=10, random_state=0, n_jobs=-1)
t_perm = time.perf_counter() - t0
print(f"permutation importance (train + test, 10 repeats): {t_perm:.1f} s")

print(f"\n{'feature':<12}{'MDI':>8}{'perm train':>12}{'perm test':>12}")
for i, n in enumerate(names):
    print(f"{n:<12}{mdi[i]:>8.3f}{perm_tr.importances_mean[i]:>12.3f}"
          f"{perm_te.importances_mean[i]:>12.3f} ± {perm_te.importances_std[i]:.3f}")

# Same model without the correlated copy: how much importance was "shared"?
keep = [i for i in range(X.shape[1]) if i != 7]
m2 = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(Xtr[:, keep], ytr)
p2 = permutation_importance(m2, Xte[:, keep], yte, n_repeats=10, random_state=0, n_jobs=-1)
print(f"\nwithout x0_copy: test acc {m2.score(Xte[:, keep], yte):.3f}, "
      f"perm(x0) = {p2.importances_mean[0]:.3f} (was {perm_te.importances_mean[0]:.3f})")


# ---------------------------------------------------------------- local (SHAP-style) explanations
def occlusion_attribution(model, sample, background):
    """phi_j = P(sample) - mean_b P(sample with feature j taken from background row b)."""
    p = model.predict_proba(sample[None])[0, 1]
    phis = []
    for j in range(len(sample)):
        batch = np.repeat(sample[None], len(background), axis=0)
        batch[:, j] = background[:, j]
        phis.append(p - model.predict_proba(batch)[:, 1].mean())
    return p, np.array(phis)


background = Xtr[rng.choice(len(Xtr), 100, replace=False)]
base_rate = model.predict_proba(background)[:, 1].mean()
picks = [int(np.argmax(model.predict_proba(Xte)[:, 1])),     # confident positive
         int(np.argmin(model.predict_proba(Xte)[:, 1])),     # confident negative
         int(np.argmin(np.abs(model.predict_proba(Xte)[:, 1] - 0.5)))]  # borderline
local = [occlusion_attribution(model, Xte[i], background) for i in picks]
print(f"\nbackground mean P(y=1) = {base_rate:.3f}")
for i, (p, phi) in zip(picks, local):
    top = np.argsort(-np.abs(phi))[:3]
    print(f"sample {i}: P={p:.3f} | top: " + ", ".join(f"{names[k]} {phi[k]:+.3f}" for k in top))

# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1])
order = np.arange(len(names))[::-1]
colors = ["#2b6cb0"] * 4 + ["#a0aec0"] * 3 + ["#dd6b20"]

ax = fig.add_subplot(gs[0, 0])
ax.barh(np.array(names)[order], mdi[order], color=np.array(colors)[order])
ax.set_title("Impurity importance (MDI, train)")

ax = fig.add_subplot(gs[0, 1])
ax.barh(np.array(names)[order], perm_tr.importances_mean[order], color=np.array(colors)[order])
ax.set_title("Permutation importance - train")
ax.axvline(0, color="k", lw=0.8)

ax = fig.add_subplot(gs[0, 2])
ax.boxplot(perm_te.importances[order].T, orientation="horizontal", tick_labels=np.array(names)[order])
ax.set_title("Permutation importance - test (10 repeats)")
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("drop in accuracy")

titles = ["confident positive", "confident negative", "borderline"]
for k, ((p, phi), t) in enumerate(zip(local, titles)):
    ax = fig.add_subplot(gs[1, k])
    ax.barh(np.array(names)[order], phi[order],
            color=["#38a169" if v > 0 else "#e53e3e" for v in phi[order]])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(f"Local: {t}, P(y=1)={p:.2f} (base {base_rate:.2f})")
    ax.set_xlabel("change in P(y=1) vs background")

fig.suptitle("Day 017 - global vs local feature importance (blue = true signal, grey = noise, "
             "orange = correlated copy)", fontsize=12)
fig.tight_layout()
fig.savefig("result.png", dpi=120)
print("saved result.png")
