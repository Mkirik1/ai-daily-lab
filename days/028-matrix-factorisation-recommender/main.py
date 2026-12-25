"""Day 028: Recommender baseline - matrix factorisation on a toy ratings matrix.

We simulate a ratings matrix from a hidden low-rank "taste" model, hide 20% of
the observed ratings, and compare how well different models predict them:

  * global mean
  * user + item biases (regularised least squares)
  * biased matrix factorisation trained with SGD (Funk-SVD style)
  * matrix factorisation trained with ALS (alternating least squares)

We also check top-10 ranking quality (precision@10 of "liked" items, rating >= 4)
against a popularity recommender, and sweep the latent rank k.
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(28)

# ---------------------------------------------------------------- data
N_USERS, N_ITEMS, TRUE_RANK, DENSITY = 400, 250, 4, 0.08

U_true = rng.normal(0, 0.8, (N_USERS, TRUE_RANK))
V_true = rng.normal(0, 0.8, (N_ITEMS, TRUE_RANK))
user_bias = rng.normal(0, 0.4, N_USERS)
item_bias = rng.normal(0, 0.6, N_ITEMS)
full = 3.4 + user_bias[:, None] + item_bias[None, :] + U_true @ V_true.T
full = np.clip(np.rint(full + rng.normal(0, 0.5, full.shape)), 1, 5)  # 1..5 stars

# Popular items get rated more often (long-tail exposure), like real catalogues.
item_pop = rng.zipf(1.6, N_ITEMS).astype(float)
item_pop = np.minimum(item_pop, 50) / np.minimum(item_pop, 50).sum()
n_obs = int(DENSITY * N_USERS * N_ITEMS)
cells = set()
while len(cells) < n_obs:
    u = rng.integers(N_USERS, size=4096)
    i = rng.choice(N_ITEMS, size=4096, p=0.5 * item_pop + 0.5 / N_ITEMS)
    cells.update(zip(u.tolist(), i.tolist()))
cells = np.array(sorted(cells))[:n_obs]
rng.shuffle(cells)
r = full[cells[:, 0], cells[:, 1]]

n_test = int(0.2 * len(r))
test, train = cells[:n_test], cells[n_test:]
r_test, r_train = r[:n_test], r[n_test:]
mu = r_train.mean()
print(f"{N_USERS} users x {N_ITEMS} items, {len(r_train)} train / {len(r_test)} test ratings "
      f"(density {DENSITY:.0%}), mean {mu:.2f}")


def rmse(pred, y):
    return float(np.sqrt(np.mean((np.clip(pred, 1, 5) - y) ** 2)))


# ---------------------------------------------------------------- models
def fit_biases(lam=5.0, iters=10):
    """Alternating closed-form updates of user and item biases."""
    bu, bi = np.zeros(N_USERS), np.zeros(N_ITEMS)
    u, i = train[:, 0], train[:, 1]
    for _ in range(iters):
        res = r_train - mu - bi[i]
        bu = np.bincount(u, res, N_USERS) / (np.bincount(u, minlength=N_USERS) + lam)
        res = r_train - mu - bu[u]
        bi = np.bincount(i, res, N_ITEMS) / (np.bincount(i, minlength=N_ITEMS) + lam)
    return bu, bi


def fit_sgd(k, epochs=100, lr=0.01, lam=0.05, history=None):
    """Biased MF: r_ui ~ mu + b_u + b_i + p_u . q_i, plain SGD over shuffled ratings."""
    P = rng.normal(0, 0.1, (N_USERS, k))
    Q = rng.normal(0, 0.1, (N_ITEMS, k))
    bu, bi = np.zeros(N_USERS), np.zeros(N_ITEMS)
    for ep in range(epochs):
        for idx in rng.permutation(len(r_train)):
            u, i = train[idx]
            e = r_train[idx] - (mu + bu[u] + bi[i] + P[u] @ Q[i])
            bu[u] += lr * (e - lam * bu[u])
            bi[i] += lr * (e - lam * bi[i])
            pu = P[u].copy()
            P[u] += lr * (e * Q[i] - lam * P[u])
            Q[i] += lr * (e * pu - lam * Q[i])
        if history is not None:
            history.append((rmse(predict(P, Q, bu, bi, train), r_train),
                            rmse(predict(P, Q, bu, bi, test), r_test)))
    return P, Q, bu, bi


def fit_als(k, iters=15, lam=2.0, history=None):
    """ALS on the residual after biases: each step is a small ridge regression per row."""
    bu, bi = fit_biases()
    res = r_train - mu - bu[train[:, 0]] - bi[train[:, 1]]
    P = rng.normal(0, 0.1, (N_USERS, k))
    Q = rng.normal(0, 0.1, (N_ITEMS, k))
    by_user = [np.where(train[:, 0] == u)[0] for u in range(N_USERS)]
    by_item = [np.where(train[:, 1] == i)[0] for i in range(N_ITEMS)]
    eye = lam * np.eye(k)
    for _ in range(iters):
        for u, idx in enumerate(by_user):
            Qi = Q[train[idx, 1]]
            P[u] = np.linalg.solve(Qi.T @ Qi + eye, Qi.T @ res[idx])
        for i, idx in enumerate(by_item):
            Pu = P[train[idx, 0]]
            Q[i] = np.linalg.solve(Pu.T @ Pu + eye, Pu.T @ res[idx])
        if history is not None:
            history.append((rmse(predict(P, Q, bu, bi, train), r_train),
                            rmse(predict(P, Q, bu, bi, test), r_test)))
    return P, Q, bu, bi


def predict(P, Q, bu, bi, pairs):
    u, i = pairs[:, 0], pairs[:, 1]
    return mu + bu[u] + bi[i] + np.sum(P[u] * Q[i], axis=1)


def precision_at_10(scores):
    """Among items NOT seen in train, how many of the top-10 are truly liked (>= 4)?"""
    seen = np.zeros((N_USERS, N_ITEMS), bool)
    seen[train[:, 0], train[:, 1]] = True
    s = np.where(seen, -np.inf, scores)
    top = np.argsort(-s, axis=1)[:, :10]
    liked = full >= 4
    return float(np.mean(np.take_along_axis(liked, top, axis=1)))


# ---------------------------------------------------------------- run
results, scores = {}, {}
t = time.perf_counter()
results["Global mean"] = (rmse(np.full(len(r_test), mu), r_test), time.perf_counter() - t)

t = time.perf_counter()
bu, bi = fit_biases()
results["User + item biases"] = (rmse(mu + bu[test[:, 0]] + bi[test[:, 1]], r_test),
                                 time.perf_counter() - t)
scores["Biases"] = mu + bu[:, None] + bi[None, :]

K = 8
sgd_hist, als_hist = [], []
t = time.perf_counter()
P, Q, sbu, sbi = fit_sgd(K, history=sgd_hist)
t_sgd = time.perf_counter() - t
results[f"Biased MF, SGD (k={K})"] = (sgd_hist[-1][1], t_sgd)
scores["MF (SGD)"] = mu + sbu[:, None] + sbi[None, :] + P @ Q.T

t = time.perf_counter()
P2, Q2, abu, abi = fit_als(K, history=als_hist)
t_als = time.perf_counter() - t
results[f"MF, ALS (k={K})"] = (als_hist[-1][1], t_als)
scores["MF (ALS)"] = mu + abu[:, None] + abi[None, :] + P2 @ Q2.T

# Oracle: the noise-free generating model, to show the irreducible error floor.
oracle = 3.4 + user_bias[:, None] + item_bias[None, :] + U_true @ V_true.T
results["Oracle (true model)"] = (rmse(oracle[test[:, 0], test[:, 1]], r_test), 0.0)

pop_counts = np.bincount(train[:, 1], minlength=N_ITEMS).astype(float)
scores["Popularity"] = np.tile(pop_counts, (N_USERS, 1))
scores["Oracle"] = oracle
p10 = {name: precision_at_10(s) for name, s in scores.items()}
print(f"base rate of liked items: {np.mean(full >= 4):.3f}")

print("\nModel                     test RMSE   fit time")
for name, (e, sec) in results.items():
    print(f"{name:25s} {e:8.3f} {sec:9.2f} s")
print("\nprecision@10 (unseen items rated >= 4):")
for name, v in p10.items():
    print(f"  {name:12s} {v:.3f}")

# Rank sweep with ALS (fast).
ranks = [1, 2, 4, 8, 16, 32]
rank_rmse = []
for k in ranks:
    h = []
    fit_als(k, iters=10, history=h)
    rank_rmse.append(h[-1][1])
print("\nALS rank sweep:", ", ".join(f"k={k}: {e:.3f}" for k, e in zip(ranks, rank_rmse)))

# ---------------------------------------------------------------- plot
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
names = list(results)
vals = [results[n][0] for n in names]
colors = ["#9aa0a6", "#9aa0a6", "#1a73e8", "#e8710a", "#34a853"]
ax[0].barh(names[::-1], vals[::-1], color=colors[::-1])
for y, v in enumerate(vals[::-1]):
    ax[0].text(v + 0.01, y, f"{v:.3f}", va="center")
ax[0].set_xlabel("test RMSE (stars, lower is better)")
ax[0].set_title("Held-out rating error")
ax[0].set_xlim(0, max(vals) * 1.2)

ax[1].plot(range(1, len(sgd_hist) + 1), [h[1] for h in sgd_hist], color="#1a73e8", label="SGD test")
ax[1].plot(range(1, len(sgd_hist) + 1), [h[0] for h in sgd_hist], "--", color="#1a73e8", label="SGD train")
ax[1].plot(range(1, len(als_hist) + 1), [h[1] for h in als_hist], color="#e8710a", label="ALS test")
ax[1].plot(range(1, len(als_hist) + 1), [h[0] for h in als_hist], "--", color="#e8710a", label="ALS train")
ax[1].axhline(results["User + item biases"][0], color="#9aa0a6", lw=1, label="biases only")
ax[1].set_xlabel("epoch / ALS iteration")
ax[1].set_ylabel("RMSE")
ax[1].set_title(f"Training curves (k={K})")
ax[1].legend(fontsize=8)

ax[2].plot(ranks, rank_rmse, "o-", color="#e8710a")
ax[2].axvline(TRUE_RANK, color="k", ls=":", lw=1, label=f"true rank = {TRUE_RANK}")
ax[2].set_xscale("log", base=2)
ax[2].set_xticks(ranks, [str(k) for k in ranks])
ax[2].set_xlabel("latent rank k")
ax[2].set_ylabel("test RMSE (ALS)")
ax[2].set_title("How many latent factors?")
ax[2].legend()
fig.suptitle("Day 028: matrix factorisation on a synthetic 400 x 250 ratings matrix")
fig.tight_layout()
fig.savefig("result.png", dpi=120)
print("saved result.png")
