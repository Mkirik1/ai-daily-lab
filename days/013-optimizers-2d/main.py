"""Day 013: Gradient descent visualised - SGD, momentum and Adam on 2D loss surfaces.

Three classic 2D test functions, each hard in a different way:
  * ill-conditioned bowl  f = 0.5 * (x^2 + 50 y^2)   (one steep, one flat direction)
  * Rosenbrock            f = (1-x)^2 + 100 (y-x^2)^2 (long curved banana valley)
  * Himmelblau            four equal minima, start near a local maximum ridge

Gradients are computed analytically and corrupted with Gaussian noise to mimic
mini-batch ("stochastic") gradients. For a fair comparison every optimizer gets
its own learning-rate grid search on every surface; we keep the best rate
(lowest median final loss over 5 noise seeds) and report:
  * median final loss after STEPS steps
  * median number of steps until loss < TOL (or "-" if never reached)
"""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STEPS = 600
TOL = 1e-3
NOISE = 0.5          # std of Gaussian noise added to every gradient component
SEEDS = range(5)
LR_GRID = np.logspace(-4, 0, 17)


# ----------------------------------------------------------------- surfaces
def bowl(p):
    x, y = p
    return 0.5 * (x**2 + 50 * y**2), np.array([x, 50 * y])


def rosenbrock(p):
    x, y = p
    f = (1 - x) ** 2 + 100 * (y - x**2) ** 2
    g = np.array([-2 * (1 - x) - 400 * x * (y - x**2), 200 * (y - x**2)])
    return f, g


def himmelblau(p):
    x, y = p
    a, b = x**2 + y - 11, x + y**2 - 7
    return a**2 + b**2, np.array([4 * a * x + 2 * b, 2 * a + 4 * b * y])


SURFACES = {
    # name: (function, start point, plot extent (xmin, xmax, ymin, ymax))
    "Ill-conditioned bowl": (bowl, np.array([-4.5, 1.0]), (-5, 5, -1.5, 1.5)),
    "Rosenbrock": (rosenbrock, np.array([-1.5, 2.0]), (-2, 2, -1, 3)),
    "Himmelblau": (himmelblau, np.array([-0.3, -0.9]), (-5, 5, -5, 5)),
}


# --------------------------------------------------------------- optimizers
def run(opt, func, start, lr, seed):
    """Run one optimizer; return path (STEPS+1, 2) and loss history (STEPS+1,)."""
    rng = np.random.default_rng(seed)
    p = start.astype(float).copy()
    v = np.zeros(2)          # momentum buffer / Adam first moment
    s = np.zeros(2)          # Adam second moment
    b1, b2, eps = 0.9, 0.999, 1e-8
    path, losses = [p.copy()], [func(p)[0]]
    for t in range(1, STEPS + 1):
        _, g = func(p)
        g = g + rng.normal(0, NOISE, 2)          # stochastic gradient
        if opt == "SGD":
            p = p - lr * g
        elif opt == "Momentum":                  # heavy ball, beta = 0.9
            v = 0.9 * v + g
            p = p - lr * v
        elif opt == "Adam":
            v = b1 * v + (1 - b1) * g
            s = b2 * s + (1 - b2) * g**2
            v_hat, s_hat = v / (1 - b1**t), s / (1 - b2**t)
            p = p - lr * v_hat / (np.sqrt(s_hat) + eps)
        f = func(p)[0]
        if not np.isfinite(f) or abs(f) > 1e8:   # diverged: freeze at a huge loss
            losses += [1e8] * (STEPS + 1 - len(losses))
            path += [path[-1]] * (STEPS + 1 - len(path))
            break
        path.append(p.copy())
        losses.append(f)
    return np.array(path), np.array(losses)


def steps_to_tol(losses):
    hit = np.nonzero(losses < TOL)[0]
    return int(hit[0]) if len(hit) else None


OPTS = ["SGD", "Momentum", "Adam"]
COLORS = {"SGD": "#1f77b4", "Momentum": "#d62728", "Adam": "#2ca02c"}

results = {}   # (surface, opt) -> dict
for sname, (func, start, _) in SURFACES.items():
    for opt in OPTS:
        best = None
        for lr in LR_GRID:
            runs = [run(opt, func, start, lr, s) for s in SEEDS]
            # a smoothed final loss (mean of last 50 steps) is less noisy than the last value
            finals = [np.mean(l[-50:]) for _, l in runs]
            score = np.median(finals)
            if best is None or score < best["score"]:
                hits = [steps_to_tol(l) for _, l in runs]
                best = dict(lr=lr, score=score, runs=runs, hits=hits)
        results[(sname, opt)] = best

# ------------------------------------------------------------------ report
print(f"{'Surface':22s} {'Optimizer':9s} {'best lr':>8s} {'final loss':>11s} {'steps<1e-3':>11s}")
for (sname, opt), r in results.items():
    ok = [h for h in r["hits"] if h is not None]
    hit_txt = f"{int(np.median(ok))} ({len(ok)}/5)" if ok else "-"
    print(f"{sname:22s} {opt:9s} {r['lr']:8.4f} {r['score']:11.2e} {hit_txt:>11s}")

# -------------------------------------------------------------------- plot
fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
for col, (sname, (func, start, ext)) in enumerate(SURFACES.items()):
    ax = axes[0, col]
    xs = np.linspace(ext[0], ext[1], 300)
    ys = np.linspace(ext[2], ext[3], 300)
    X, Y = np.meshgrid(xs, ys)
    Z = func(np.array([X, Y]))[0]
    ax.contourf(X, Y, np.log1p(Z), levels=40, cmap="Greys")
    ax.contour(X, Y, np.log1p(Z), levels=20, colors="white", linewidths=0.4)
    for opt in OPTS:
        path = results[(sname, opt)]["runs"][0][0]          # seed 0 trajectory
        ax.plot(path[:, 0], path[:, 1], "-", color=COLORS[opt], lw=1.4,
                label=f"{opt} (lr={results[(sname, opt)]['lr']:.3g})")
        ax.plot(path[-1, 0], path[-1, 1], "o", color=COLORS[opt], ms=6)
    ax.plot(*start, "k*", ms=13, label="start")
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_title(sname)
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1, col]
    for opt in OPTS:
        L = np.array([l for _, l in results[(sname, opt)]["runs"]])
        ax.semilogy(np.median(L, axis=0), color=COLORS[opt], label=opt)
    ax.axhline(TOL, color="k", ls=":", lw=1, label=f"tol {TOL:g}")
    ax.set_xlabel("step"); ax.set_ylabel("loss (median of 5 seeds)")
    ax.set_ylim(1e-5, None)
    ax.legend(fontsize=8)

fig.suptitle(f"SGD vs Momentum vs Adam, noisy gradients (σ={NOISE}), best learning rate per optimizer",
             fontsize=13)
fig.tight_layout()
fig.savefig("result.png", dpi=110)
print("saved result.png")
