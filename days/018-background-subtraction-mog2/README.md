# Day 018: Background subtraction (MOG2) on a generated video

**Question:** how much better is MOG2 than simple frame differencing for a fixed camera, and when does it fail?

**Data:** synthetic 320×240 video, 300 frames per scenario, exact masks known. The first 60 frames are empty; then a car,
a ball and a box cross the scene. The car and ball cast soft shadows, which do *not* count as foreground.
Scenarios: clean, flicker (rippling patch), drift (brightness falls by 35%), busy (the car shuttles over the same road), stopped (the car parks).

Pixel F1 on frames 60–299:

| Method | Clean | Flicker | Drift | Busy | Stopped | ms/frame |
|---|---|---|---|---|---|---|
| First-frame difference | 0.826 | 0.642 | 0.092 | 0.820 | **0.822** | 0.17 |
| Running average (rate 0.01) | 0.826 | 0.785 | 0.755 | 0.814 | 0.770 | 0.27 |
| MOG2 raw (shadows kept) | 0.818 | 0.792 | 0.709 | 0.769 | 0.570 | 1.65 |
| **MOG2 cleaned** (no shadows, median, closing) | **0.967** | **0.965** | **0.959** | **0.901** | 0.628 | 1.94 |

Frames until less than half of the parked car is still detected:

| Method | Measured | Predicted from the weight update |
|---|---|---|
| MOG2, history 100 | 3 | 2 |
| MOG2, history 200 | 14 | 13 |
| MOG2, history 500 | 18 | 15 |
| MOG2, history 1000 | 18 | 15 |
| Running average | 108 | – |
| First-frame difference | never | – |

![result](result.png)

**Takeaway:** MOG2 wins only after its shadow label is dropped and the mask is cleaned (F1 0.82 → 0.97 on the clean clip); raw, it is no better than a running average.
It absorbs a parked car within 18 frames, and a longer `history` barely helps this early in a clip, because OpenCV's automatic learning rate starts at 1/(2·frame) — use a separate tracker or freeze learning if stopped objects matter.

Run: `python main.py` (about 17 s on CPU)
