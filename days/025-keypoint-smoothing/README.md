# Day 025: Keypoint smoothing: moving average vs Kalman filter

**Question:** a pose / hand tracker gives jittery keypoints with occasional glitches and missed frames. Which real-time smoother cleans them best without adding lag?

**Data:** 20 synthetic fingertip tracks (300 frames at 30 fps, smooth motion plus one fast 150 px swipe), corrupted with 4 px Gaussian jitter, 3 % glitch frames (±40 px) and 5 % dropped frames. Each smoother's one parameter is tuned on 8 separate validation tracks.

| Method | RMSE, px | RMSE on fastest 10 % frames | Jitter, px/frame² | Lag, frames |
|---|---|---|---|---|
| Raw (hold last point) | 11.23 | 11.43 | 16.75 | 0.00 |
| Moving average (window 2) | 8.85 | 10.63 | 7.35 | 0.60 |
| EMA (alpha 0.6) | 8.68 | 11.13 | 7.88 | 1.00 |
| **Kalman, constant velocity + outlier gating** | **5.36** | **7.53** | 5.77 | 0.05 |
| Kalman + RTS smoother (offline, uses future frames) | 2.62 | 3.50 | 0.48 | 0.00 |

True motion jitter is 0.38 px/frame². Jitter = mean |second difference| of the output.

![result](result.png)

**Takeaway:** averaging filters must keep a tiny window, otherwise they lag behind fast moves, so they barely remove jitter and still pass glitches through. A constant-velocity Kalman filter predicts motion (no lag), rejects glitches with a chi-square gate and bridges dropouts, halving the error; if a few frames of latency are acceptable, the RTS smoother halves it again.

Run: `python main.py`
