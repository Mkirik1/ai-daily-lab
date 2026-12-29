"""Day 032: fairness in RL - a waiting-time fairness reward on a toy traffic light.

A single intersection has two approaches: a busy North-South road and a quiet
East-West side street. Every step the agent either keeps the current green
phase or switches it (switching costs an all-red step with no departures).

Two tabular Q-learning agents are trained on the same simulator:
  * "queue"   reward = -(total queue length)              -> efficient but can starve the side street
  * "fair"    reward = -(total queue) - beta * (max head-of-line wait / 10)^2
They are compared with a fixed-time cycle and a greedy "longest queue first" rule
on mean wait, 95th-percentile wait, worst wait per direction and throughput.
"""
import time
from collections import deque

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARRIVAL = (0.50, 0.12)   # Poisson arrival rate per step: (NS, EW)
SERVICE = 1              # cars that leave per step on the green approach
SWITCH_LOSS = 1          # all-red steps after every switch
EP_LEN = 1000
TRAIN_EPISODES = 400
EVAL_STEPS = 20000
SEEDS = [0, 1, 2, 3, 4]
BETA = 1.0               # weight of the fairness term

Q_BINS = np.array([0, 1, 3, 6, 11])        # queue length bins
W_BINS = np.array([0, 6, 16, 31, 61])      # head-of-line waiting-time bins (steps)


class Intersection:
    """Two-phase signal. phase 0 = NS green, phase 1 = EW green."""

    def __init__(self, rng):
        self.rng = rng
        self.reset()

    def reset(self):
        self.t = 0
        self.phase = 0
        self.red_left = 0
        self.queues = [deque(), deque()]   # arrival times of waiting cars
        self.waits = [[], []]              # completed waits per direction
        return self.state()

    def head_wait(self, d):
        return self.t - self.queues[d][0] if self.queues[d] else 0

    def state(self):
        qb = [int(np.searchsorted(Q_BINS, len(q), side="right") - 1) for q in self.queues]
        wb = [int(np.searchsorted(W_BINS, self.head_wait(d), side="right") - 1) for d in (0, 1)]
        return (qb[0], qb[1], wb[0], wb[1], self.phase, int(self.red_left > 0))

    def step(self, switch):
        if switch and self.red_left == 0:
            self.phase = 1 - self.phase
            self.red_left = SWITCH_LOSS
        # arrivals
        for d in (0, 1):
            for _ in range(self.rng.poisson(ARRIVAL[d])):
                self.queues[d].append(self.t)
        # departures on the green approach (none during all-red)
        if self.red_left > 0:
            self.red_left -= 1
        else:
            q = self.queues[self.phase]
            for _ in range(min(SERVICE, len(q))):
                self.waits[self.phase].append(self.t - q.popleft())
        self.t += 1
        return self.state()


def reward(env, kind):
    r = -float(len(env.queues[0]) + len(env.queues[1]))
    if kind == "fair":
        r -= BETA * (max(env.head_wait(0), env.head_wait(1)) / 10.0) ** 2
    return r


def train(kind, seed):
    rng = np.random.default_rng(seed)
    env = Intersection(rng)
    Q = np.zeros((5, 5, 5, 5, 2, 2, 2))
    alpha, gamma = 0.1, 0.95
    curve = []
    for ep in range(TRAIN_EPISODES):
        eps = max(0.02, 1.0 - ep / (0.6 * TRAIN_EPISODES))
        s = env.reset()
        for _ in range(EP_LEN):
            a = int(rng.integers(2)) if rng.random() < eps else int(np.argmax(Q[s]))
            s2 = env.step(a)
            r = reward(env, kind) / 10.0
            Q[s + (a,)] += alpha * (r + gamma * Q[s2].max() - Q[s + (a,)])
            s = s2
        w = env.waits[0] + env.waits[1]
        curve.append(np.mean(w) if w else np.nan)
    return Q, curve


def evaluate(policy, seed):
    env = Intersection(np.random.default_rng(1000 + seed))
    s = env.reset()
    for _ in range(EVAL_STEPS):
        s = env.step(policy(env, s))
    # cars still in the queue count with their wait so far (otherwise starvation hides)
    waits = [env.waits[d] + [env.t - a for a in env.queues[d]] for d in (0, 1)]
    served = len(env.waits[0]) + len(env.waits[1])
    return waits, served / EVAL_STEPS


def fixed_time(green=(20, 8)):
    def pol(env, s):
        cycle = green[0] + green[1] + 2 * SWITCH_LOSS
        pos = env.t % cycle
        want = 0 if pos < green[0] + SWITCH_LOSS else 1
        return int(want != env.phase)
    return pol


def longest_queue(env, s):
    return int(len(env.queues[1 - env.phase]) > len(env.queues[env.phase]) + 1)


def greedy(Q):
    return lambda env, s: int(np.argmax(Q[s]))


def summarize(results):
    all_w = np.concatenate([np.concatenate([w[0], w[1]]) for w, _ in results])
    return {
        "mean": all_w.mean(),
        "p95": np.percentile(all_w, 95),
        "max_ns": np.mean([max(w[0]) for w, _ in results]),
        "max_ew": np.mean([max(w[1]) for w, _ in results]),
        "mean_ew": np.mean(np.concatenate([w[1] for w, _ in results])),
        "thr": np.mean([t for _, t in results]),
        "all": all_w,
    }


def main():
    rows, curves, train_time = {}, {}, {}
    rows["Fixed-time 20/8"] = summarize([evaluate(fixed_time(), s) for s in SEEDS])
    rows["Longest queue first"] = summarize([evaluate(longest_queue, s) for s in SEEDS])
    for kind, name in [("queue", "Q-learning, queue reward"), ("fair", "Q-learning, fair reward")]:
        res, cs, t0 = [], [], time.time()
        for s in SEEDS:
            Q, c = train(kind, s)
            cs.append(c)
            res.append(evaluate(greedy(Q), s))
        train_time[name] = (time.time() - t0) / len(SEEDS)
        rows[name] = summarize(res)
        curves[name] = np.nanmean(np.array(cs), axis=0)

    print(f"{'Policy':28s} {'mean':>6s} {'p95':>6s} {'maxNS':>6s} {'maxEW':>6s} {'meanEW':>7s} {'thr':>6s}")
    for name, r in rows.items():
        print(f"{name:28s} {r['mean']:6.1f} {r['p95']:6.1f} {r['max_ns']:6.0f} {r['max_ew']:6.0f} "
              f"{r['mean_ew']:7.1f} {r['thr']:6.3f}")
    for name, t in train_time.items():
        print(f"train time / seed, {name}: {t:.1f} s")

    # ---- plot ----
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for name, c in curves.items():
        k = 10
        sm = np.convolve(c, np.ones(k) / k, mode="valid")
        ax[0].plot(np.arange(len(sm)) + k, sm, label=name)
    ax[0].set(title="Training: mean wait of served cars", xlabel="episode", ylabel="steps")
    ax[0].legend()

    names = list(rows)
    x = np.arange(len(names))
    ax[1].bar(x - 0.2, [rows[n]["max_ns"] for n in names], 0.4, label="worst wait NS")
    ax[1].bar(x + 0.2, [rows[n]["max_ew"] for n in names], 0.4, label="worst wait EW")
    ax[1].set_xticks(x, [n.replace(", ", "\n") for n in names], fontsize=8)
    ax[1].set(title="Worst-case wait per direction (eval)", ylabel="steps")
    ax[1].legend()

    bins = np.arange(0, 121, 4)
    for n in names:
        h, _ = np.histogram(np.clip(rows[n]["all"], 0, 120), bins=bins, density=True)
        ax[2].step(bins[:-1], h, where="post", label=n)
    ax[2].set_yscale("log")
    ax[2].set(title="Wait-time distribution (clipped at 120)", xlabel="wait (steps)", ylabel="density")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("result.png", dpi=120)
    print("saved result.png")


if __name__ == "__main__":
    main()
