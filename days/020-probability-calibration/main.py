"""Day 020: Calibrated probabilities - reliability diagram before and after calibration.

A classifier is calibrated if, among all cases where it says "70%", about 70% are positive.
The data is synthetic, so the TRUE probability of every case is known and we can compare
each model with an oracle that no model can beat on average.
  1. train five classifiers, read their raw probabilities
  2. fit a calibrator (Platt sigmoid or isotonic) on a separate calibration set
  3. compare Brier score, calibration error and the cost of decisions on a large test set
  4. repeat with smaller calibration sets: how much data does each calibrator need?
"""
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

N_TRAIN, N_CAL, N_TEST, REPEATS = 2000, 2000, 20000, 5
CAL_SIZES = [50, 100, 200, 500, 1000, 2000]
N_BINS = 15
# decision problem: an inspection costs 1, a missed failure costs 10
COST_CHECK, COST_MISS = 1.0, 10.0
THRESHOLD = COST_CHECK / COST_MISS              # inspect if p > 0.1 (optimal for true p)


def make_data(n, rng):
    """Six independent signals, four near-copies of the first two, four pure-noise columns."""
    z = rng.normal(size=(n, 6))
    logit = -1.3 + 1.2 * z[:, 0] - 0.9 * z[:, 1] + 0.7 * z[:, 2] + 0.8 * z[:, 3] * z[:, 4] + 0.5 * np.abs(z[:, 5])
    p = 1 / (1 + np.exp(-logit))
    copies = np.repeat(z[:, :2], 2, axis=1) + rng.normal(scale=0.3, size=(n, 4))
    X = np.hstack([z, copies, rng.normal(size=(n, 4))])
    return X, (rng.random(n) < p).astype(int), p


def bins_of(prob, y):
    """Equal-width bins: mean prediction, observed positive rate and count per bin."""
    idx = np.minimum((prob * N_BINS).astype(int), N_BINS - 1)
    count = np.bincount(idx, minlength=N_BINS)
    ok = count > 0
    total = np.maximum(count, 1)
    return (np.bincount(idx, prob, N_BINS) / total)[ok], (np.bincount(idx, y, N_BINS) / total)[ok], count[ok]


def ece(prob, y):
    """Expected calibration error: average |prediction - observed rate|, weighted by bin size."""
    conf, rate, count = bins_of(prob, y)
    return np.sum(count * np.abs(conf - rate)) / count.sum()


def cost(prob, y):
    """Average cost per case when we inspect everything above the threshold."""
    act = prob > THRESHOLD
    return np.mean(np.where(act, COST_CHECK, COST_MISS * y))


def raw_probability(model, X):
    """predict_proba, or a naive sigmoid of the margin for models that have no probabilities."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return 1 / (1 + np.exp(-model.decision_function(X)))


def calibrate(model, method, X, y):
    """The trained model stays frozen; only the 1-D score -> probability map is fitted."""
    return CalibratedClassifierCV(FrozenEstimator(model), method=method).fit(X, y)


MODELS = {
    "Logistic regression": lambda s: make_pipeline(StandardScaler(), LogisticRegression()),
    "Gaussian naive Bayes": lambda s: GaussianNB(),
    "Linear SVM": lambda s: make_pipeline(StandardScaler(), LinearSVC()),
    "Random forest": lambda s: RandomForestClassifier(300, n_jobs=-1, random_state=s),
    "Gradient boosting": lambda s: HistGradientBoostingClassifier(
        max_iter=300, early_stopping=False, random_state=s),
}
METHODS = ["raw", "sigmoid", "isotonic"]
METRICS = {"brier": brier_score_loss, "ece": lambda y, p: ece(p, y),
           "auc": roc_auc_score, "cost": lambda y, p: cost(p, y)}

# ---------------------------------------------------------------- run
t0 = time.perf_counter()
res = {(m, k): {q: [] for q in METRICS} for m in MODELS for k in METHODS}
oracle = {q: [] for q in METRICS}
size_brier = {(m, k): np.zeros((REPEATS, len(CAL_SIZES))) for m in MODELS for k in METHODS[1:]}
pooled = {(m, k): [] for m in MODELS for k in METHODS}     # test predictions for the diagrams
pooled_y, always, never = [], [], []

for rep in range(REPEATS):
    rng = np.random.default_rng(200 + rep)
    Xtr, ytr, _ = make_data(N_TRAIN, rng)
    Xca, yca, _ = make_data(N_CAL, rng)
    Xte, yte, pte = make_data(N_TEST, rng)
    pooled_y.append(yte)
    always.append(COST_CHECK)
    never.append(COST_MISS * yte.mean())
    for q, f in METRICS.items():
        oracle[q].append(f(yte, pte))
    for name, build in MODELS.items():
        model = build(rep).fit(Xtr, ytr)
        for k in METHODS:
            if k == "raw":
                prob = raw_probability(model, Xte)
            else:
                for i, n in enumerate(CAL_SIZES):           # last size is the full set
                    prob = calibrate(model, k, Xca[:n], yca[:n]).predict_proba(Xte)[:, 1]
                    size_brier[name, k][rep, i] = brier_score_loss(yte, prob)
            pooled[name, k].append(prob)
            for q, f in METRICS.items():
                res[name, k][q].append(f(yte, prob))

y_all = np.concatenate(pooled_y)
print(f"positive rate {y_all.mean():.3f}, {REPEATS} repeats, test {N_TEST} cases each")
print(f"\n{'model':<22}{'method':<10}{'Brier':>8}{'+-':>7}{'ECE':>8}{'+-':>7}{'AUC':>8}{'cost':>8}{'+-':>7}")
for m in MODELS:
    for k in METHODS:
        r = res[m, k]
        print(f"{m:<22}{k:<10}{np.mean(r['brier']):>8.4f}{np.std(r['brier']):>7.4f}{np.mean(r['ece']):>8.4f}"
              f"{np.std(r['ece']):>7.4f}{np.mean(r['auc']):>8.4f}{np.mean(r['cost']):>8.4f}{np.std(r['cost']):>7.4f}")
print(f"{'True probability':<32}{np.mean(oracle['brier']):>8.4f}{'':7}{np.mean(oracle['ece']):>8.4f}"
      f"{'':7}{np.mean(oracle['auc']):>8.4f}{np.mean(oracle['cost']):>8.4f}")
print(f"cost of always inspecting {np.mean(always):.3f}, never inspecting {np.mean(never):.3f}")

print("\nBrier score minus raw Brier score vs calibration set size (negative = calibration helps)")
print(f"{'model':<22}{'method':<10}" + "".join(f"{n:>9}" for n in CAL_SIZES))
gain = {}
for (m, k), v in size_brier.items():
    gain[m, k] = (v - np.array(res[m, "raw"]["brier"])[:, None]).mean(axis=0)
    print(f"{m:<22}{k:<10}" + "".join(f"{g:>+9.4f}" for g in gain[m, k]))
print(f"\ntotal {time.perf_counter() - t0:.1f} s")

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
colors = dict(zip(MODELS, ["#4a5568", "#dd6b20", "#38a169", "#2b6cb0", "#805ad5"]))
titles = {"raw": "Before: raw probabilities", "sigmoid": "After: sigmoid (Platt)", "isotonic": "After: isotonic"}
for ax, k in zip(axes[0], METHODS):
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="perfect")
    for m, c in colors.items():
        conf, rate, count = bins_of(np.concatenate(pooled[m, k]), y_all)
        keep = count >= 100                               # skip bins that are only noise
        ax.plot(conf[keep], rate[keep], "o-", ms=4, color=c, label=m)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="predicted probability", ylabel="observed positive rate", title=titles[k])
    ax.grid(alpha=0.3)
axes[0, 0].legend(fontsize=8, loc="upper left")

pos, shades = np.arange(len(MODELS)), {"raw": "#cbd5e0", "sigmoid": "#63b3ed", "isotonic": "#2b6cb0"}
for ax, q, label in ((axes[1, 0], "ece", "expected calibration error (lower is better)"),
                     (axes[1, 1], "cost", "average cost per case (lower is better)")):
    for j, k in enumerate(METHODS):
        ax.bar(pos + (j - 1) * 0.27, [np.mean(res[m, k][q]) for m in MODELS], 0.26, color=shades[k],
               yerr=[np.std(res[m, k][q]) for m in MODELS], label=k, error_kw={"lw": 0.8})
    ax.axhline(np.mean(oracle[q]), color="#c53030", ls="--", lw=1, label="true probability")
    ax.set_xticks(pos, [m.replace(" ", "\n", 1) for m in MODELS], fontsize=9)
    ax.set_ylabel(label)
    ax.legend(fontsize=8)
axes[1, 0].set_title("Calibration error")
axes[1, 1].set_title("Inspect if p > 0.1 (check = 1, missed failure = 10)")
axes[1, 1].set_ylim(0, 1.6)                   # room for the legend

ax = axes[1, 2]
for m in ("Logistic regression", "Random forest", "Gradient boosting"):
    for k, ls in (("sigmoid", "--"), ("isotonic", "-")):
        ax.plot(CAL_SIZES, gain[m, k], ls, marker="o", ms=4, color=colors[m], label=f"{m}, {k}")
ax.axhline(0, color="k", lw=1)
ax.set_xscale("log")
ax.set_xticks(CAL_SIZES, CAL_SIZES)
ax.minorticks_off()
ax.set_xlabel("calibration set size")
ax.set_ylabel("change in Brier score (below 0 = helps)")
ax.set_title("How much calibration data is needed?")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

fig.suptitle("Day 020 - are predicted probabilities honest? Reliability before and after calibration", fontsize=13)
fig.tight_layout()
fig.savefig("result.png", dpi=110)
print("saved result.png")
