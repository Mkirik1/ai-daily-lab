"""Day 015: Time-series forecasting baselines.

Question: on an hourly sensor-like series with trend, daily seasonality and noise,
how much does a simple linear model on lag features beat naive baselines?

Methods (all forecast H=24 hours ahead from each forecast origin):
  * naive            - repeat the last observed value
  * seasonal naive   - repeat the value from the same hour yesterday
  * moving average   - mean of the last 24 hours
  * linear (lags)    - ridge regression on the last 48 values + hour-of-day,
                       one direct model per horizon step
Evaluation: rolling origin over the last 30 days (one origin every 13 h, so all hours of day are covered).
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge

rng = np.random.default_rng(15)
H, LAGS, PERIOD = 24, 48, 24


def make_series(n_days=120):
    """Hourly series: trend + daily cycle + weekly bump + AR(1) noise."""
    t = np.arange(n_days * 24)
    trend = 0.01 * t
    daily = 5 * np.sin(2 * np.pi * t / 24) + 2 * np.sin(4 * np.pi * t / 24)
    weekly = 1.5 * ((t // 24) % 7 >= 5)  # weekend offset
    noise = np.zeros_like(t, dtype=float)
    eps = rng.normal(0, 1.0, len(t))
    for i in range(1, len(t)):
        noise[i] = 0.7 * noise[i - 1] + eps[i]
    return 50 + trend + daily + weekly + noise


def features(y, end):
    """Lag window ending at index `end` (exclusive) plus hour-of-day one-hot."""
    lags = y[end - LAGS:end]
    hour = np.zeros(24)
    hour[end % 24] = 1
    return np.concatenate([lags - lags[-1], hour])  # level-normalised lags


def fit_linear(y, train_end):
    X, Y = [], []
    for end in range(LAGS, train_end - H + 1):
        X.append(features(y, end))
        Y.append(y[end:end + H] - y[end - 1])  # predict change from last value
    X, Y = np.array(X), np.array(Y)
    return Ridge(alpha=1.0).fit(X, Y)  # multi-output = one direct model per step


def forecast(method, y, end, model=None):
    hist = y[:end]
    if method == "Naive":
        return np.full(H, hist[-1])
    if method == "Seasonal naive":
        return hist[-PERIOD:][:H]
    if method == "Moving average (24h)":
        return np.full(H, hist[-24:].mean())
    if method == "Linear (48 lags)":
        return hist[-1] + model.predict(features(y, end)[None])[0]
    raise ValueError(method)


def main():
    y = make_series()
    n = len(y)
    test_days = 30
    first_origin = n - test_days * 24
    t0 = time.time()
    model = fit_linear(y, first_origin)
    fit_s = time.time() - t0

    methods = ["Naive", "Seasonal naive", "Moving average (24h)", "Linear (48 lags)"]
    errs = {m: [] for m in methods}  # each entry: abs error vector over horizon
    example = {}
    origins = range(first_origin, n - H + 1, 13)  # step 13 h so origins cover every hour of day
    for k, end in enumerate(origins):
        truth = y[end:end + H]
        for m in methods:
            pred = forecast(m, y, end, model)
            errs[m].append(np.abs(pred - truth))
            if k == len(origins) - 1:
                example[m] = pred

    print(f"Series: {n} hourly points, {len(origins)} test origins, linear fit {fit_s:.2f}s")
    print(f"{'Method':24s} {'MAE':>6s} {'RMSE':>6s} {'MAE h1':>7s} {'MAE h24':>8s}")
    rows = {}
    for m in methods:
        e = np.array(errs[m])
        mae, rmse = e.mean(), np.sqrt((e ** 2).mean())
        rows[m] = (mae, rmse, e[:, 0].mean(), e[:, -1].mean())
        print(f"{m:24s} {mae:6.3f} {rmse:6.3f} {rows[m][2]:7.3f} {rows[m][3]:8.3f}")

    # ---- figure ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    end = list(origins)[-1]
    ctx = np.arange(end - 72, end)
    ax.plot(ctx, y[ctx], color="#444", lw=1.5, label="history")
    ax.plot(np.arange(end, end + H), y[end:end + H], color="black", lw=2, ls="--", label="truth")
    colors = ["#e07b39", "#3b8ea5", "#9b59b6", "#2a9d4a"]
    for m, c in zip(methods, colors):
        ax.plot(np.arange(end, end + H), example[m], color=c, lw=1.8, label=m)
    ax.axvline(end, color="grey", lw=0.8)
    ax.set_title("Last test origin: 72 h history, 24 h forecasts")
    ax.set_xlabel("hour index"); ax.set_ylabel("value")
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    for m, c in zip(methods, colors):
        ax.plot(np.arange(1, H + 1), np.array(errs[m]).mean(0), color=c, lw=2, marker="o", ms=3, label=m)
    ax.set_title(f"MAE by forecast horizon ({len(origins)} rolling origins)")
    ax.set_xlabel("hours ahead"); ax.set_ylabel("MAE")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("result.png", dpi=120)
    print("saved result.png")


if __name__ == "__main__":
    main()
