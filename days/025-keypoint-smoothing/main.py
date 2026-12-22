"""Day 025: keypoint smoothing - moving average vs Kalman filter on noisy tracks.

A pose / hand-tracking model outputs one (x, y) per keypoint per frame. The
estimates jitter, sometimes jump (detector glitch) and sometimes vanish
(occlusion). We simulate that on synthetic fingertip trajectories and compare
causal (real-time) smoothers:

  * raw detections
  * moving average (last N frames)
  * exponential moving average (EMA)
  * constant-velocity Kalman filter with outlier gating
and one offline reference: the Kalman filter + RTS smoother (uses future frames).

Metrics: RMSE to the true position, jitter (mean |second difference|, i.e.
frame-to-frame acceleration noise) and lag (best time shift vs the truth).
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FPS = 30
N_FRAMES = 300          # 10 seconds
NOISE_PX = 4.0          # detector jitter (std, pixels)
OUTLIER_P = 0.03        # probability of a glitch frame
OUTLIER_PX = 40.0       # glitch size
DROPOUT_P = 0.05        # probability a frame has no detection
N_TRACKS = 20


def make_track(rng):
    """Smooth fingertip path: sum of sines plus a fast 'swipe' segment."""
    t = np.arange(N_FRAMES) / FPS
    f = rng.uniform(0.1, 0.35, size=4)
    ph = rng.uniform(0, 2 * np.pi, size=4)
    x = 320 + 120 * np.sin(2 * np.pi * f[0] * t + ph[0]) + 30 * np.sin(2 * np.pi * f[1] * t + ph[1])
    y = 240 + 90 * np.sin(2 * np.pi * f[2] * t + ph[2]) + 25 * np.sin(2 * np.pi * f[3] * t + ph[3])
    # a quick swipe: 150 px in 0.4 s at a random moment
    s = rng.integers(60, N_FRAMES - 60)
    ramp = np.clip((np.arange(N_FRAMES) - s) / (0.4 * FPS), 0, 1)
    x = x + 150 * (3 * ramp**2 - 2 * ramp**3)
    return np.stack([x, y], axis=1)


def corrupt(truth, rng):
    meas = truth + rng.normal(0, NOISE_PX, truth.shape)
    glitch = rng.random(len(truth)) < OUTLIER_P
    meas[glitch] += rng.normal(0, OUTLIER_PX, (glitch.sum(), 2))
    drop = rng.random(len(truth)) < DROPOUT_P
    meas[drop] = np.nan
    return meas


def hold_last(meas):
    """Raw output: if a frame is missing, the app shows the last known point."""
    out = meas.copy()
    for i in range(1, len(out)):
        if np.isnan(out[i, 0]):
            out[i] = out[i - 1]
    if np.isnan(out[0, 0]):
        out[0] = np.nanmean(meas[:10], axis=0)
        for i in range(1, len(out)):
            if np.isnan(out[i, 0]):
                out[i] = out[i - 1]
    return out


def moving_average(meas, n=5):
    raw = hold_last(meas)
    out = np.empty_like(raw)
    for i in range(len(raw)):
        out[i] = raw[max(0, i - n + 1): i + 1].mean(axis=0)
    return out


def ema(meas, alpha=0.35):
    raw = hold_last(meas)
    out = np.empty_like(raw)
    out[0] = raw[0]
    for i in range(1, len(raw)):
        out[i] = alpha * raw[i] + (1 - alpha) * out[i - 1]
    return out


def kalman(meas, q=2000.0, r=NOISE_PX**2, gate=16.0, smooth=False):
    """Constant-velocity Kalman filter per frame, state [x, y, vx, vy].

    q: white-acceleration noise density (px^2/s^3); r: measurement variance.
    gate: chi-square threshold (2 dof) on the innovation; bigger = glitch, skip.
    smooth=True runs the Rauch-Tung-Striebel backward pass (offline).
    """
    dt = 1.0 / FPS
    F = np.eye(4); F[0, 2] = F[1, 3] = dt
    H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1
    G = np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    Q = np.zeros((4, 4))
    for a, b in [(0, 2), (1, 3)]:
        Q[np.ix_([a, b], [a, b])] = q * G
    R = np.eye(2) * r

    first = np.where(~np.isnan(meas[:, 0]))[0][0]
    x = np.array([meas[first, 0], meas[first, 1], 0, 0], float)
    P = np.diag([r, r, 500.0**2, 500.0**2])
    n = len(meas)
    xs_f, Ps_f, xs_p, Ps_p = np.zeros((n, 4)), np.zeros((n, 4, 4)), np.zeros((n, 4)), np.zeros((n, 4, 4))
    misses = 0
    for i in range(n):
        x = F @ x
        P = F @ P @ F.T + Q
        xs_p[i], Ps_p[i] = x, P
        z = meas[i]
        if not np.isnan(z[0]):
            y = z - H @ x
            S = H @ P @ H.T + R
            d2 = y @ np.linalg.solve(S, y)
            # accept if consistent, or if we have been rejecting for a while
            # (the target really moved and the filter must re-lock)
            if d2 < gate or misses >= 3:
                K = P @ H.T @ np.linalg.inv(S)
                x = x + K @ y
                P = (np.eye(4) - K @ H) @ P
                misses = 0
            else:
                misses += 1
        xs_f[i], Ps_f[i] = x, P
    if not smooth:
        return xs_f[:, :2]
    xs = xs_f.copy()
    for i in range(n - 2, -1, -1):
        C = Ps_f[i] @ F.T @ np.linalg.inv(Ps_p[i + 1])
        xs[i] = xs_f[i] + C @ (xs[i + 1] - xs_p[i + 1])
    return xs[:, :2]


def rmse(a, b):
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def jitter(a):
    return float(np.mean(np.linalg.norm(np.diff(a, n=2, axis=0), axis=1)))


def lag_frames(est, truth, max_lag=10):
    """Shift that best aligns the estimate with the truth (positive = late)."""
    errs = [rmse(est[k:], truth[: len(truth) - k]) for k in range(max_lag + 1)]
    return int(np.argmin(errs))


def tune(fn, grid, val):
    """Pick the parameter with the lowest mean RMSE on validation tracks."""
    scores = [np.mean([rmse(fn(me, g), tr) for tr, me in val]) for g in grid]
    return grid[int(np.argmin(scores))]


def main():
    # every smoother gets its one knob tuned on separate validation tracks
    vrng = np.random.default_rng(1)
    val = []
    for _ in range(8):
        tr = make_track(vrng)
        val.append((tr, corrupt(tr, vrng)))
    n_ma = tune(moving_average, [2, 3, 4, 5, 7, 9], val)
    a_ema = tune(ema, [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], val)
    q_kf = tune(lambda me, q: kalman(me, q=q), [1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6], val)
    q_rts = tune(lambda me, q: kalman(me, q=q, smooth=True), [1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6], val)
    print(f"tuned: MA window {n_ma}, EMA alpha {a_ema}, Kalman q {q_kf:g}, RTS q {q_rts:g}")

    rng = np.random.default_rng(25)
    methods = {
        "Raw (hold last)": hold_last,
        f"Moving average ({n_ma})": lambda m: moving_average(m, n_ma),
        f"EMA (alpha {a_ema})": lambda m: ema(m, a_ema),
        "Kalman CV + gating": lambda m: kalman(m, q=q_kf),
        "Kalman + RTS (offline)": lambda m: kalman(m, q=q_rts, smooth=True),
    }
    MA, EMA = f"Moving average ({n_ma})", f"EMA (alpha {a_ema})"
    stats = {k: {"rmse": [], "jit": [], "lag": [], "swipe": [], "ms": []} for k in methods}
    tracks = []
    for _ in range(N_TRACKS):
        truth = make_track(rng)
        meas = corrupt(truth, rng)
        speed = np.linalg.norm(np.gradient(truth, axis=0), axis=1)
        fast = speed > np.percentile(speed, 90)   # fastest 10 % of frames
        outs = {}
        for name, fn in methods.items():
            t0 = time.perf_counter()
            est = fn(meas)
            stats[name]["ms"].append((time.perf_counter() - t0) * 1000)
            outs[name] = est
            stats[name]["rmse"].append(rmse(est, truth))
            stats[name]["jit"].append(jitter(est))
            stats[name]["lag"].append(lag_frames(est, truth))
            stats[name]["swipe"].append(rmse(est[fast], truth[fast]))
        tracks.append((truth, meas, outs))

    print(f"{N_TRACKS} tracks x {N_FRAMES} frames @ {FPS} fps, noise {NOISE_PX} px, "
          f"glitches {OUTLIER_P:.0%}, dropouts {DROPOUT_P:.0%}")
    print(f"truth jitter: {np.mean([jitter(t[0]) for t in tracks]):.2f} px")
    print(f"{'method':26s} {'RMSE':>6s} {'fast RMSE':>9s} {'jitter':>7s} {'lag fr':>7s} {'ms/track':>8s}")
    rows = []
    for name, s in stats.items():
        r = [np.mean(s["rmse"]), np.mean(s["swipe"]), np.mean(s["jit"]), np.mean(s["lag"]), np.mean(s["ms"])]
        rows.append((name, r))
        print(f"{name:26s} {r[0]:6.2f} {r[1]:9.2f} {r[2]:7.2f} {r[3]:7.2f} {r[4]:8.2f}")

    # ---- figure ----
    truth, meas, outs = tracks[0]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    ax = axes[0]
    ax.plot(meas[:, 0], meas[:, 1], ".", color="0.65", ms=3, label="detections")
    ax.plot(truth[:, 0], truth[:, 1], "k-", lw=2, label="truth")
    ax.plot(outs[MA][:, 0], outs[MA][:, 1], lw=1.2, label=MA)
    ax.plot(outs["Kalman CV + gating"][:, 0], outs["Kalman CV + gating"][:, 1], lw=1.2, label="Kalman")
    ax.set_title("Track 1 in the image plane"); ax.invert_yaxis(); ax.set_aspect("equal")
    ax.legend(fontsize=8); ax.set_xlabel("x, px"); ax.set_ylabel("y, px")

    ax = axes[1]
    t = np.arange(N_FRAMES) / FPS
    speed = np.linalg.norm(np.gradient(truth, axis=0), axis=1)
    c = int(np.argmax(speed)); sl = slice(max(0, c - 30), min(N_FRAMES, c + 30))
    ax.plot(t[sl], meas[sl, 0], ".", color="0.65", label="detections")
    ax.plot(t[sl], truth[sl, 0], "k-", lw=2, label="truth")
    for name in [MA, EMA, "Kalman CV + gating", "Kalman + RTS (offline)"]:
        ax.plot(t[sl], outs[name][sl, 0], lw=1.4, label=name)
    ax.set_title("Zoom on the fast swipe (x over time)"); ax.set_xlabel("time, s"); ax.set_ylabel("x, px")
    ax.legend(fontsize=8)

    ax = axes[2]
    names = [n for n, _ in rows]
    xr = np.arange(len(names))
    ax.bar(xr - 0.2, [r[0] for _, r in rows], 0.4, label="RMSE, px")
    ax.bar(xr + 0.2, [r[2] for _, r in rows], 0.4, label="jitter, px/frame²")
    ax.set_xticks(xr); ax.set_xticklabels([n.replace(" (", "\n(").replace(" + ", "\n+ ") for n in names], fontsize=8)
    ax.set_title(f"Mean over {N_TRACKS} tracks (lower is better)"); ax.legend()
    fig.tight_layout()
    fig.savefig("result.png", dpi=110)
    print("saved result.png")


if __name__ == "__main__":
    main()
