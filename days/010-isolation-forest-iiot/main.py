"""Day 010: Anomaly detection with Isolation Forest on sensor-like data (IIoT).

We simulate a machine with three sensors (temperature, vibration, current) sampled
once a minute for 7 days, inject three kinds of faults (spikes, a slow drift and a
stuck sensor), then compare:
  * a per-sensor z-score threshold (|z| > 3) on raw values,
  * Isolation Forest on raw values,
  * Isolation Forest on raw values + rolling-window features
    (deviation from window mean, log-std, slope per sensor, temp-vs-current residual).
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

rng = np.random.default_rng(42)
N = 7 * 24 * 60                      # one sample per minute, 7 days
t = np.arange(N)
day = 2 * np.pi * t / (24 * 60)

# --- Normal behaviour: daily load cycle shared by all sensors + noise -------
load = 0.5 + 0.4 * np.sin(day - 1.0)
temp = 60 + 8 * load + rng.normal(0, 0.6, N)
vib = 2.0 + 1.2 * load + rng.normal(0, 0.15, N)
curr = 10 + 6 * load + rng.normal(0, 0.4, N)
X = np.stack([temp, vib, curr], axis=1)
labels = np.zeros(N, dtype=int)
kind = np.array([""] * N, dtype=object)

# --- Fault 1: short spikes in vibration (bearing knocks) -------------------
for s in rng.choice(np.arange(500, N - 500), 25, replace=False):
    X[s:s + 3, 1] += rng.uniform(1.0, 2.0)
    labels[s:s + 3] = 1
    kind[s:s + 3] = "spike"

# --- Fault 2: slow overheating drift with current still normal -------------
a, b = int(2.3 * 1440), int(2.3 * 1440) + 600
X[a:b, 0] += np.linspace(0, 9, b - a)
labels[a + 150:b] = 1                 # label once drift exceeds ~2 degrees
kind[a + 150:b] = "drift"

# --- Fault 3: stuck vibration sensor (flat line) ---------------------------
c, d = int(5.1 * 1440), int(5.1 * 1440) + 400
X[c:d, 1] = X[c, 1]
labels[c:d] = 1
kind[c:d] = "stuck"


def rolling_features(X, w=30):
    """Deviation from window mean, log-std and slope of each sensor over a trailing window of w minutes."""
    feats = []
    xs = np.arange(w) - (w - 1) / 2
    for j in range(X.shape[1]):
        col = X[:, j]
        pad = np.concatenate([np.full(w - 1, col[0]), col])
        win = np.lib.stride_tricks.sliding_window_view(pad, w)
        feats += [col - win.mean(1), np.log(win.std(1) + 1e-3), (win * xs).sum(1) / (xs ** 2).sum()]
    # residual vs. the cross-sensor relation (temperature explained by current)
    coef = np.polyfit(X[:, 2], X[:, 0], 1)
    feats.append(X[:, 0] - np.polyval(coef, X[:, 2]))
    feats += [X[:, j] for j in range(X.shape[1])]   # keep raw levels too
    return np.stack(feats, axis=1)


def evaluate(name, score, flag):
    return dict(name=name, auc=roc_auc_score(labels, score),
                precision=precision_score(labels, flag, zero_division=0),
                recall=recall_score(labels, flag),
                f1=f1_score(labels, flag),
                rec={k: flag[kind == k].mean() for k in ["spike", "drift", "stuck"]})


contam = labels.mean()
results, scores = [], {}

# 1) z-score baseline
z = np.abs((X - X.mean(0)) / X.std(0)).max(1)
results.append(evaluate("Z-score |z|>3 (raw)", z, (z > 3).astype(int)))
scores["Z-score"] = z

# 2) Isolation Forest on raw values
t0 = time.time()
iso = IsolationForest(n_estimators=300, contamination=contam, random_state=0).fit(X)
s_raw = -iso.score_samples(X)
results.append(evaluate("IsolationForest (raw)", s_raw, (iso.predict(X) == -1).astype(int)))
t_raw = time.time() - t0
scores["IF raw"] = s_raw

# 3) Isolation Forest on rolling-window features (standardised)
t0 = time.time()
F = rolling_features(X)
F = (F - F.mean(0)) / F.std(0)
iso_f = IsolationForest(n_estimators=300, contamination=contam, random_state=0).fit(F)
s_feat = -iso_f.score_samples(F)
results.append(evaluate("IsolationForest (raw + window feats)", s_feat,
                        (iso_f.predict(F) == -1).astype(int)))
t_feat = time.time() - t0
scores["IF features"] = s_feat

print(f"samples={N}, anomaly share={contam:.3f}, fit time raw={t_raw:.2f}s feat={t_feat:.2f}s")
print(f"{'method':36s} {'AUC':>6s} {'P':>6s} {'R':>6s} {'F1':>6s}  recall spike/drift/stuck")
for r in results:
    rr = r["rec"]
    print(f"{r['name']:36s} {r['auc']:6.3f} {r['precision']:6.3f} {r['recall']:6.3f} "
          f"{r['f1']:6.3f}  {rr['spike']:.2f}/{rr['drift']:.2f}/{rr['stuck']:.2f}")

# --- Plot -----------------------------------------------------------------
fig, axes = plt.subplots(5, 1, figsize=(13, 11), sharex=True)
hours = t / 60
names = ["Temperature, °C", "Vibration, mm/s", "Current, A"]
for j in range(3):
    axes[j].plot(hours, X[:, j], lw=0.5, color="0.35")
    axes[j].scatter(hours[labels == 1], X[labels == 1, j], s=3, color="crimson",
                    label="true anomaly")
    axes[j].set_ylabel(names[j], fontsize=9)
axes[0].legend(loc="upper right", fontsize=8)
for ax, key, title in [(axes[3], "IF raw", "IF score (raw values)"),
                       (axes[4], "IF features", "IF score (raw + window)")]:
    sc = scores[key]
    thr = np.quantile(sc, 1 - contam)
    ax.plot(hours, sc, lw=0.5, color="tab:blue")
    ax.axhline(thr, color="orange", ls="--", lw=1, label="threshold")
    ax.fill_between(hours, sc.min(), sc.max(), where=labels == 1, color="crimson",
                    alpha=0.12, label="true anomaly")
    ax.set_ylabel(title, fontsize=9)
    ax.legend(loc="upper right", fontsize=8)
axes[-1].set_xlabel("time, hours")
fig.suptitle("Isolation Forest on simulated IIoT sensors: spikes, drift and a stuck sensor")
fig.tight_layout()
fig.savefig("result.png", dpi=120)
print("saved result.png")
