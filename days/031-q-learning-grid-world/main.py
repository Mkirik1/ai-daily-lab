"""Day 031: Q-learning on a grid world.

A small 8x8 grid with walls, a "lava" strip and a goal. We train tabular
Q-learning (off-policy) and SARSA (on-policy) with epsilon-greedy exploration,
and compare both against the exact optimum from value iteration.

Saves result.png: learning curves, value map + greedy policy, and paths.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------
# . free, # wall, L lava (-50, episode ends), G goal (+10, episode ends), S start
GRID = [
    "S.......",
    ".##..#..",
    "...#.#..",
    ".#...#..",
    ".#.LLL..",
    ".#......",
    "...##.#.",
    "LLL....G",
]
H, W = len(GRID), len(GRID[0])
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # up, right, down, left
ARROWS = ["↑", "→", "↓", "←"]
STEP_R, LAVA_R, GOAL_R = -1.0, -50.0, 10.0
SLIP = 0.1  # probability the agent moves in a random direction instead
GAMMA = 0.97
MAX_STEPS = 200

cells = {(r, c): GRID[r][c] for r in range(H) for c in range(W)}
START = next(p for p, v in cells.items() if v == "S")
N_S, N_A = H * W, len(ACTIONS)


def idx(p):
    return p[0] * W + p[1]


def move(p, a):
    """Deterministic move; walls and borders keep the agent in place."""
    r, c = p[0] + ACTIONS[a][0], p[1] + ACTIONS[a][1]
    if not (0 <= r < H and 0 <= c < W) or cells[(r, c)] == "#":
        return p
    return (r, c)


def outcome(p):
    """Reward and terminal flag for entering cell p."""
    v = cells[p]
    if v == "L":
        return LAVA_R, True
    if v == "G":
        return GOAL_R, True
    return STEP_R, False


def step(p, a, rng):
    if rng.random() < SLIP:
        a = rng.integers(N_A)
    q = move(p, a)
    r, done = outcome(q)
    return q, r, done


# ----------------------------------------------------------------------------
# Exact optimum: value iteration on the known model
# ----------------------------------------------------------------------------
def value_iteration(tol=1e-8):
    V = np.zeros(N_S)
    terminal = np.array([cells[(i // W, i % W)] in "LG#" for i in range(N_S)])
    while True:
        Q = np.zeros((N_S, N_A))
        for s in range(N_S):
            if terminal[s]:
                continue
            p = (s // W, s % W)
            for a in range(N_A):
                for b in range(N_A):  # intended action a, actual action b
                    prob = (1 - SLIP) * (a == b) + SLIP / N_A
                    q = move(p, b)
                    r, done = outcome(q)
                    Q[s, a] += prob * (r + (0 if done else GAMMA * V[idx(q)]))
        V_new = np.where(terminal, 0, Q.max(1))
        if np.abs(V_new - V).max() < tol:
            return V_new, Q
        V = V_new


# ----------------------------------------------------------------------------
# Tabular agents
# ----------------------------------------------------------------------------
SNAP_EVERY = 100


def train(method, episodes, rng, curve):
    """Tabular Q-learning (off-policy) or SARSA (on-policy), epsilon-greedy.

    Epsilon decays linearly from 1.0 to 0.05 over the first 60% of episodes.
    Every SNAP_EVERY episodes the greedy policy is evaluated and its mean
    return is appended to `curve`.
    """
    Q = np.zeros((N_S, N_A))
    eval_rng = np.random.default_rng(rng.integers(1 << 30))
    alpha, eps_start, eps_end = 0.2, 1.0, 0.05
    for ep in range(episodes):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / (0.6 * episodes))
        p = START
        s = idx(p)
        a = rng.integers(N_A) if rng.random() < eps else rng.choice(np.flatnonzero(Q[s] == Q[s].max()))
        for _ in range(MAX_STEPS):
            q, r, done = step(p, a, rng)
            s2 = idx(q)
            a2 = rng.integers(N_A) if rng.random() < eps else rng.choice(np.flatnonzero(Q[s2] == Q[s2].max()))
            if done:
                target = r
            elif method == "Q-learning":
                target = r + GAMMA * Q[s2].max()
            else:
                target = r + GAMMA * Q[s2, a2]
            Q[s, a] += alpha * (target - Q[s, a])
            p, s, a = q, s2, a2
            if done:
                break
        if (ep + 1) % SNAP_EVERY == 0:
            curve.append(evaluate(Q, eval_rng, n=200)[0])
    return Q


def evaluate(Q, rng, n=2000):
    """Mean return / success rate of the greedy policy (with slip noise)."""
    rets, goals, lavas = [], 0, 0
    for _ in range(n):
        p, total = START, 0.0
        for _ in range(MAX_STEPS):
            q, r, done = step(p, int(Q[idx(p)].argmax()), rng)
            total += r
            p = q
            if done:
                goals += cells[p] == "G"
                lavas += cells[p] == "L"
                break
        rets.append(total)
    return np.mean(rets), goals / n, lavas / n


def greedy_path(Q):
    p, path = START, [START]
    for _ in range(60):
        p = move(p, int(Q[idx(p)].argmax()))
        path.append(p)
        if cells[p] in "LG":
            break
    return path


def policy_agreement(Q, Q_opt):
    """Share of free cells where the greedy action is (one of) the optimal ones."""
    ok, n = 0, 0
    for s in range(N_S):
        if cells[(s // W, s % W)] in "#LG":
            continue
        n += 1
        opt = np.flatnonzero(np.isclose(Q_opt[s], Q_opt[s].max(), atol=1e-6))
        ok += int(Q[s].argmax()) in opt
    return ok / n


def main():
    episodes, seeds = 3000, 5
    V_opt, Q_opt = value_iteration()
    eval_rng = np.random.default_rng(123)
    opt_ret, opt_goal, opt_lava = evaluate(Q_opt, eval_rng)

    results, curves, last_Q = {}, {}, {}
    for method in ["Q-learning", "SARSA"]:
        stats, ep_returns = [], []
        t0 = time.time()
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            # train, logging greedy-policy return every SNAP_EVERY episodes
            curve = []
            Q = train(method, episodes, np.random.default_rng(seed), curve)
            ep_returns.append(curve)
            ret, goal, lava = evaluate(Q, np.random.default_rng(1000 + seed))
            stats.append((ret, goal, lava, policy_agreement(Q, Q_opt)))
            last_Q[method] = Q
        dt = (time.time() - t0) / seeds
        results[method] = np.array(stats).mean(0).tolist() + [dt]
        curves[method] = np.array(ep_returns)

    # --- report -------------------------------------------------------------
    print(f"Grid {H}x{W}, slip={SLIP}, gamma={GAMMA}, {episodes} episodes x {seeds} seeds")
    print(f"{'Policy':<16}{'mean return':>12}{'goal %':>8}{'lava %':>8}{'opt. actions':>14}{'train s':>9}")
    print(f"{'Value iteration':<16}{opt_ret:>12.2f}{100*opt_goal:>8.1f}{100*opt_lava:>8.1f}{'100.0%':>14}{'-':>9}")
    for m, (ret, goal, lava, agree, dt) in results.items():
        print(f"{m:<16}{ret:>12.2f}{100*goal:>8.1f}{100*lava:>8.1f}{100*agree:>13.1f}%{dt:>9.2f}")

    # --- plot ---------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    x = np.arange(1, curves["SARSA"].shape[1] + 1) * SNAP_EVERY
    colors = {"Q-learning": "#1f77b4", "SARSA": "#d62728"}
    for m, c in curves.items():
        mu, sd = c.mean(0), c.std(0)
        axes[0].plot(x, mu, color=colors[m], label=m)
        axes[0].fill_between(x, mu - sd, mu + sd, color=colors[m], alpha=0.15)
    axes[0].axhline(opt_ret, color="k", ls="--", lw=1, label="value iteration")
    axes[0].set(xlabel="training episode", ylabel="greedy-policy return (mean of 200 runs)",
                title="Learning curves (5 seeds, ±1 sd)", ylim=(-60, 0))
    axes[0].legend(loc="lower right")

    def draw_grid(ax, title):
        img = np.zeros((H, W, 3)) + 1.0
        for (r, c), v in cells.items():
            img[r, c] = {"#": (0.3, 0.3, 0.3), "L": (1.0, 0.55, 0.3),
                         "G": (0.5, 0.9, 0.5)}.get(v, (1, 1, 1))
        ax.imshow(img)
        ax.set_xticks(np.arange(-0.5, W), minor=True)
        ax.set_yticks(np.arange(-0.5, H), minor=True)
        ax.grid(which="minor", color="0.8")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title)

    # value map + greedy arrows of Q-learning
    Q = last_Q["Q-learning"]
    ax = axes[1]
    draw_grid(ax, "Q-learning: V(s) = max Q and greedy policy")
    Vq = Q.max(1).reshape(H, W)
    free = np.array([[cells[(r, c)] in "S." for c in range(W)] for r in range(H)])
    im = ax.imshow(np.where(free, Vq, np.nan), cmap="viridis", alpha=0.75)
    for r in range(H):
        for c in range(W):
            if free[r, c]:
                ax.text(c, r, ARROWS[int(Q[idx((r, c))].argmax())], ha="center",
                        va="center", color="white", fontsize=14, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # greedy paths of each method vs optimum
    ax = axes[2]
    draw_grid(ax, "Greedy paths from S")
    for m, Qm, col, off in [("value iteration", Q_opt, "k", 0.0),
                            ("Q-learning", last_Q["Q-learning"], colors["Q-learning"], -0.12),
                            ("SARSA", last_Q["SARSA"], colors["SARSA"], 0.12)]:
        path = np.array(greedy_path(Qm), dtype=float)
        ax.plot(path[:, 1] + off, path[:, 0] + off, "-o", color=col, ms=3, lw=2,
                label=f"{m} ({len(path) - 1} steps)")
    ax.text(START[1], START[0], "S", ha="center", va="center", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1, fontsize=9)

    fig.suptitle(f"Day 031: tabular Q-learning vs SARSA on an {H}x{W} grid world "
                 f"(slip {SLIP:.0%}, lava -50, goal +10)")
    fig.tight_layout()
    fig.savefig("result.png", dpi=110)
    print("saved result.png")


if __name__ == "__main__":
    main()
