"""Day 033: GRU vs 1D-CNN on keypoint-like gesture sequences.

We simulate the 2D track of one keypoint (think: a wrist from a pose model)
performing one of six gestures inside a longer, otherwise idle recording:

    0 circle clockwise      1 circle counter-clockwise
    2 horizontal wave       3 vertical wave
    4 diagonal swipe        5 figure-eight

Two sequence models are written from scratch in NumPy (forward + backward,
Adam optimiser), so the script runs without PyTorch:

    * GRU (one layer) reading the sequence step by step, last hidden state -> class
    * 1D-CNN: two "same" convolutions + ReLU, global average pooling -> class

A logistic regression on the flattened sequence is the non-sequential baseline.
Besides the usual test set we also test on a *shifted* set where the gesture
starts later than anything seen in training, to check time-shift robustness.

Saves result.png: sample tracks, learning curves and accuracy table as bars.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

RNG = np.random.default_rng(33)
T = 48                       # frames per recording
CLASSES = ["circle CW", "circle CCW", "h-wave", "v-wave", "diag swipe", "figure-8"]
N_CLS = len(CLASSES)


# ----------------------------------------------------------------------------
# Synthetic keypoint data
# ----------------------------------------------------------------------------
def gesture(cls, n, rng):
    """Return an (n, 2) trajectory of gesture `cls`, roughly unit-sized."""
    cycles = rng.uniform(1.0, 2.0)
    phase = rng.uniform(0, 2 * np.pi)
    s = np.linspace(0, 2 * np.pi * cycles, n) + phase
    ax, ay = rng.uniform(0.7, 1.3, size=2)
    if cls == 0:
        x, y = np.cos(-s), np.sin(-s)
    elif cls == 1:
        x, y = np.cos(s), np.sin(s)
    elif cls == 2:
        x, y = np.sin(s), 0.15 * np.sin(2 * s)
    elif cls == 3:
        x, y = 0.15 * np.sin(2 * s), np.sin(s)
    elif cls == 4:
        u = np.sin(s)
        x, y = u, u + 0.1 * np.cos(s)
    else:
        x, y = np.sin(s), 0.6 * np.sin(2 * s)
    return np.stack([ax * x, ay * y], axis=1)


def make_set(n, onset_range, rng, noise=0.35):
    """Recordings of length T: idle jitter, then a gesture starting at a random onset."""
    X = np.zeros((n, T, 2))
    y = rng.integers(0, N_CLS, size=n)
    for i in range(n):
        length = rng.integers(24, 33)
        onset = rng.integers(onset_range[0], min(onset_range[1], T - length) + 1)
        track = np.zeros((T, 2))
        track[onset:onset + length] = gesture(y[i], length, rng)
        track[onset + length:] = track[onset + length - 1]      # hand rests where it stopped
        track += rng.normal(0, noise, size=(T, 2))               # detector jitter
        track += rng.normal(0, 0.5, size=2)                      # person stands elsewhere
        X[i] = track - track.mean(axis=0)                        # per-sequence centring
    return X, y


X_tr, y_tr = make_set(1800, (0, 8), RNG)
X_te, y_te = make_set(600, (0, 8), RNG)
X_sh, y_sh = make_set(600, (14, 24), RNG)   # later onset than any training sample


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))


def softmax_xent(logits, y):
    """Mean cross-entropy and its gradient w.r.t. logits."""
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    loss = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    p[np.arange(len(y)), y] -= 1
    return loss, p / len(y)


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr, self.t = params, lr, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads, clip=5.0):
        norm = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
        scale = min(1.0, clip / (norm + 1e-12))     # global gradient clipping
        self.t += 1
        for k, g in grads.items():
            g = g * scale
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            self.p[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


# ----------------------------------------------------------------------------
# GRU classifier
# ----------------------------------------------------------------------------
class GRU:
    def __init__(self, d_in, hidden, n_out, rng):
        H = hidden
        s_in, s_h = 1 / np.sqrt(d_in), 1 / np.sqrt(H)
        self.H = H
        self.p = {
            "W": rng.uniform(-s_in, s_in, (d_in, 3 * H)),   # input -> [z, r, n]
            "U": rng.uniform(-s_h, s_h, (H, 3 * H)),        # hidden -> [z, r, n]
            "b": np.zeros(3 * H),
            "Wo": rng.normal(0, s_h, (H, n_out)),
            "bo": np.zeros(n_out),
        }

    def forward(self, X):
        B, Tn, _ = X.shape
        H, p = self.H, self.p
        h = np.zeros((B, H))
        self.cache = []
        xw = X @ p["W"] + p["b"]                           # (B, T, 3H) all input terms at once
        for t in range(Tn):
            hu = h @ p["U"][:, :2 * H]
            z = sigmoid(xw[:, t, :H] + hu[:, :H])
            r = sigmoid(xw[:, t, H:2 * H] + hu[:, H:])
            rh = r * h
            n = np.tanh(xw[:, t, 2 * H:] + rh @ p["U"][:, 2 * H:])
            h_new = (1 - z) * n + z * h
            self.cache.append((h, z, r, rh, n))
            h = h_new
        self.X, self.h_last = X, h
        return h @ p["Wo"] + p["bo"]

    def backward(self, dlogits):
        H, p = self.H, self.p
        g = {k: np.zeros_like(v) for k, v in p.items()}
        g["Wo"] = self.h_last.T @ dlogits
        g["bo"] = dlogits.sum(0)
        dh = dlogits @ p["Wo"].T
        dxw = np.zeros(self.X.shape[:2] + (3 * H,))
        for t in reversed(range(self.X.shape[1])):
            h, z, r, rh, n = self.cache[t]
            dn = dh * (1 - z)
            dz = dh * (h - n)
            dh_prev = dh * z
            dan = dn * (1 - n ** 2)
            g["U"][:, 2 * H:] += rh.T @ dan
            drh = dan @ p["U"][:, 2 * H:].T
            dr = drh * h
            dh_prev += drh * r
            daz = dz * z * (1 - z)
            dar = dr * r * (1 - r)
            dzr = np.concatenate([daz, dar], axis=1)
            g["U"][:, :2 * H] += h.T @ dzr
            dh_prev += dzr @ p["U"][:, :2 * H].T
            dxw[:, t] = np.concatenate([daz, dar, dan], axis=1)
            dh = dh_prev
        g["W"] = np.einsum("btd,btk->dk", self.X, dxw)
        g["b"] = dxw.sum((0, 1))
        return g


# ----------------------------------------------------------------------------
# 1D-CNN classifier
# ----------------------------------------------------------------------------
def im2col(X, k):
    """(B, T, C) -> (B, T, k*C) windows with 'same' zero padding."""
    pad = k // 2
    Xp = np.pad(X, ((0, 0), (pad, pad), (0, 0)))
    return np.concatenate([Xp[:, j:j + X.shape[1]] for j in range(k)], axis=2)


def col2im(dcols, k, C):
    """Adjoint of im2col: scatter window gradients back to (B, T, C)."""
    B, Tn, _ = dcols.shape
    pad = k // 2
    dXp = np.zeros((B, Tn + 2 * pad, C))
    for j in range(k):
        dXp[:, j:j + Tn] += dcols[:, :, j * C:(j + 1) * C]
    return dXp[:, pad:pad + Tn]


class CNN1D:
    def __init__(self, d_in, f1, f2, k, n_out, rng):
        self.k, self.d_in, self.f1 = k, d_in, f1
        self.p = {
            "W1": rng.normal(0, np.sqrt(2 / (k * d_in)), (k * d_in, f1)), "b1": np.zeros(f1),
            "W2": rng.normal(0, np.sqrt(2 / (k * f1)), (k * f1, f2)), "b2": np.zeros(f2),
            "Wo": rng.normal(0, np.sqrt(1 / f2), (f2, n_out)), "bo": np.zeros(n_out),
        }

    def forward(self, X):
        p, k = self.p, self.k
        self.c1 = im2col(X, k)
        self.a1 = np.maximum(0, self.c1 @ p["W1"] + p["b1"])
        self.c2 = im2col(self.a1, k)
        self.a2 = np.maximum(0, self.c2 @ p["W2"] + p["b2"])
        self.pool = self.a2.mean(axis=1)                      # global average over time
        return self.pool @ p["Wo"] + p["bo"]

    def backward(self, dlogits):
        p, k = self.p, self.k
        g = {"Wo": self.pool.T @ dlogits, "bo": dlogits.sum(0)}
        dpool = dlogits @ p["Wo"].T
        da2 = np.repeat(dpool[:, None, :], self.a2.shape[1], axis=1) / self.a2.shape[1]
        dz2 = da2 * (self.a2 > 0)
        g["W2"] = np.einsum("btc,btf->cf", self.c2, dz2)
        g["b2"] = dz2.sum((0, 1))
        da1 = col2im(dz2 @ p["W2"].T, k, self.f1) * (self.a1 > 0)
        g["W1"] = np.einsum("btc,btf->cf", self.c1, da1)
        g["b1"] = da1.sum((0, 1))
        return g


# ----------------------------------------------------------------------------
# Gradient check (tiny), so we trust the hand-written backward passes
# ----------------------------------------------------------------------------
def grad_check(model, X, y, eps=1e-5):
    _, d = softmax_xent(model.forward(X), y)
    g = model.backward(d)
    worst = 0.0
    for k, P in model.p.items():
        for _ in range(3):
            idx = tuple(RNG.integers(0, s) for s in P.shape)
            old = P[idx]
            P[idx] = old + eps
            lp, _ = softmax_xent(model.forward(X), y)
            P[idx] = old - eps
            lm, _ = softmax_xent(model.forward(X), y)
            P[idx] = old
            num = (lp - lm) / (2 * eps)
            worst = max(worst, abs(num - g[k][idx]) / max(1e-8, abs(num) + abs(g[k][idx])))
    return worst


chk_rng = np.random.default_rng(0)
print(f"grad check GRU: max rel err {grad_check(GRU(2, 5, N_CLS, chk_rng), X_tr[:4, :10], y_tr[:4]):.1e}")
print(f"grad check CNN: max rel err {grad_check(CNN1D(2, 4, 6, 5, N_CLS, chk_rng), X_tr[:4, :10], y_tr[:4]):.1e}")


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def accuracy(model, X, y):
    return float((model.forward(X).argmax(1) == y).mean())


def train(model, lr, epochs=30, batch=32, seed=0):
    rng = np.random.default_rng(seed)
    opt = Adam(model.p, lr)
    hist = {"loss": [], "test": []}
    t0 = time.time()
    for _ in range(epochs):
        order = rng.permutation(len(X_tr))
        losses = []
        for i in range(0, len(order), batch):
            b = order[i:i + batch]
            loss, d = softmax_xent(model.forward(X_tr[b]), y_tr[b])
            opt.step(model.backward(d))
            losses.append(loss)
        hist["loss"].append(np.mean(losses))
        hist["test"].append(accuracy(model, X_te, y_te))
    return hist, time.time() - t0


def n_params(model):
    return sum(v.size for v in model.p.values())


results = {}

gru = GRU(2, 32, N_CLS, np.random.default_rng(1))
h_gru, t_gru = train(gru, lr=5e-3)
results["GRU (32 units)"] = (gru, h_gru, t_gru, n_params(gru))

cnn = CNN1D(2, 16, 32, 5, N_CLS, np.random.default_rng(2))
h_cnn, t_cnn = train(cnn, lr=3e-3)
results["1D-CNN (16-32, k=5)"] = (cnn, h_cnn, t_cnn, n_params(cnn))

# Non-sequential baseline: logistic regression on the flattened (T*2) vector
t0 = time.time()
sc = StandardScaler().fit(X_tr.reshape(len(X_tr), -1))
lr_model = LogisticRegression(max_iter=3000).fit(sc.transform(X_tr.reshape(len(X_tr), -1)), y_tr)
t_lr = time.time() - t0


def lr_acc(X, y):
    return float((lr_model.predict(sc.transform(X.reshape(len(X), -1))) == y).mean())


rows = [("Logistic regression (flat)", lr_acc(X_te, y_te), lr_acc(X_sh, y_sh), t_lr,
         lr_model.coef_.size + lr_model.intercept_.size)]
for name, (m, h, t, npar) in results.items():
    rows.append((name, accuracy(m, X_te, y_te), accuracy(m, X_sh, y_sh), t, npar))

print(f"\n{'Model':30s} {'test acc':>9s} {'shifted acc':>12s} {'train s':>8s} {'params':>7s}")
for name, a, s, t, npar in rows:
    print(f"{name:30s} {a:9.3f} {s:12.3f} {t:8.1f} {npar:7d}")


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
fig = plt.figure(figsize=(15, 8))
gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.1])
for c in range(N_CLS):
    ax = fig.add_subplot(gs[0, c])
    i = np.flatnonzero(y_te == c)[0]
    ax.plot(X_te[i, :, 0], X_te[i, :, 1], "-", color="0.75", lw=1)
    sc_ = ax.scatter(X_te[i, :, 0], X_te[i, :, 1], c=np.arange(T), cmap="viridis", s=12)
    ax.set_title(CLASSES[c], fontsize=10)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([]); ax.set_yticks([])
fig.text(0.5, 0.925, "one test track per class (colour = time)", ha="center", fontsize=9, color="0.3")

ax = fig.add_subplot(gs[1, :3])
colors = {"GRU (32 units)": "tab:blue", "1D-CNN (16-32, k=5)": "tab:orange"}
for name, (_, h, _, _) in results.items():
    ep = np.arange(1, len(h["test"]) + 1)
    ax.plot(ep, h["test"], "-", color=colors[name], label=f"{name}: test acc")
    ax.plot(ep, np.array(h["loss"]) / max(h["loss"]), "--", color=colors[name], alpha=0.6,
            label=f"{name}: train loss (scaled)")
ax.set_xlabel("epoch"); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
ax.set_title("learning curves"); ax.legend(fontsize=8, loc="center right")

ax = fig.add_subplot(gs[1, 3:])
names = [r[0] for r in rows]
xpos = np.arange(len(rows))
b1 = ax.bar(xpos - 0.2, [r[1] for r in rows], 0.4, label="test (onset 0–8)", color="tab:green")
b2 = ax.bar(xpos + 0.2, [r[2] for r in rows], 0.4, label="shifted (onset 14–24)", color="tab:red")
ax.bar_label(b1, fmt="%.2f", fontsize=8); ax.bar_label(b2, fmt="%.2f", fontsize=8)
ax.set_xticks(xpos); ax.set_xticklabels(names, fontsize=8)
ax.set_ylim(0, 1.1); ax.set_ylabel("accuracy"); ax.legend(fontsize=8, loc="lower right")
ax.set_title("accuracy: in-distribution vs later gesture onset")

fig.suptitle("Day 033: GRU vs 1D-CNN on keypoint gesture sequences (NumPy, from scratch)", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig("result.png", dpi=120)
print("saved result.png")
