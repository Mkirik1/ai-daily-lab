"""Day 018: Background subtraction with MOG2 on a generated video.

A synthetic fixed-camera video is rendered frame by frame, so the exact
foreground mask is known. Moving objects cast soft shadows (NOT foreground).
The first 60 frames are empty, then objects cross the scene.
Five scenarios stress different assumptions:
  clean     : static textured background + mild sensor noise
  flicker   : a water-like patch whose brightness ripples all the time
  drift     : global brightness slowly falls by 35% (sunset)
  busy      : the car shuttles over the same road all the time
  stopped   : the car parks in the middle of the clip and stays there
Four methods, scored by pixel F1 after a warm-up period:
  first-frame diff : |frame - frame 0| > T
  running average  : |frame - slowly updated mean| > T
  MOG2 raw         : every non-zero MOG2 pixel (shadows count as foreground)
  MOG2 cleaned     : shadow label removed + median filter + closing
Finally we measure how fast MOG2 absorbs a parked car for several `history` values.
"""
import time

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

W, H, N, WARMUP = 320, 240, 300, 60
THRESH = 30                    # grey-level threshold for the two simple methods
PARK_FRAME = 110               # when the object stops in the "stopped" scenario
EXAMPLE_FRAME = 120            # frame shown in the figure
SCENARIOS = ["clean", "flicker", "drift", "busy", "stopped"]
METHODS = ["first-frame diff", "running average", "MOG2 raw", "MOG2 cleaned"]


# ---------------------------------------------------------------- video
def make_background(rng):
    """Smooth random texture plus a road-like band."""
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W, 3)).astype(np.float32), (0, 0), 6)
    bg = 125 + 18 * tex / tex.std()
    bg[130:215] = bg[130:215] * 0.4 + 70
    return bg.astype(np.float32)


def bounce(t, start, speed, lo, hi):
    """Position moving back and forth between lo and hi."""
    span = hi - lo
    p = (start - lo + speed * t) % (2 * span)
    return lo + (p if p <= span else 2 * span - p)


def render(scenario, seed=18):
    """Yield (frame uint8 BGR, ground-truth bool mask, shadow bool mask)."""
    rng = np.random.default_rng(seed)
    bg = make_background(rng)
    xx = np.arange(W, dtype=np.float32)[None, :]
    yy = np.arange(H, dtype=np.float32)[:, None]
    for t in range(N):
        img = bg.copy()
        if scenario == "flicker":
            ripple = 22 * np.sin(0.35 * xx + 0.9 * t) * np.sin(0.25 * yy + 0.5 * t)
            img[:90, 200:] += ripple[:90, 200:, None]

        # object positions: a "car", a ball and a small box; all off-screen during warm-up
        k = t - WARMUP
        if k < 0:
            car_x = -100
        elif scenario == "busy":
            car_x = bounce(k, -40, 3.0, -40, 280)
        elif scenario == "stopped":
            car_x = -40 + 3.6 * min(k, PARK_FRAME - WARMUP)
        else:
            car_x = -40 + 3.0 * (k % 150)            # one pass every 150 frames
        car = (int(car_x), 170)
        ball = (int(340 - 1.7 * k) if k >= 0 else -100, int(60 + 25 * np.sin(t / 18)))
        box = (int(-12 + 1.4 * k) if k >= 0 else -100, 105)

        gt, shadow = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
        cv2.ellipse(shadow, (car[0] + 10, car[1] + 20), (36, 9), 0, 0, 360, 1, -1)
        cv2.ellipse(shadow, (ball[0] + 9, ball[1] + 15), (14, 6), 0, 0, 360, 1, -1)
        img[shadow > 0] *= 0.65                      # shadows only darken the scene

        for draw, colour in (
            (lambda m, c: cv2.rectangle(m, (car[0] - 28, car[1] - 15), (car[0] + 28, car[1] + 15), c, -1), (50, 60, 215)),
            (lambda m, c: cv2.circle(m, ball, 14, c, -1), (60, 220, 235)),
            (lambda m, c: cv2.rectangle(m, (box[0] - 8, box[1] - 8), (box[0] + 8, box[1] + 8), c, -1), (225, 120, 40)),
        ):
            draw(img, colour)
            draw(gt, 1)

        if scenario == "drift":
            img *= 1 - 0.35 * t / (N - 1)
        img += rng.normal(0, 5, img.shape)           # sensor noise
        yield np.clip(img, 0, 255).astype(np.uint8), gt > 0, (shadow > 0) & (gt == 0)


# ---------------------------------------------------------------- methods
class Methods:
    """Runs all four methods on the same stream and times each one."""

    def __init__(self, history=200):
        self.first = self.avg = None
        self.mog = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=16, detectShadows=True)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.ms = dict.fromkeys(METHODS, 0.0)

    def step(self, frame):
        out = {}
        if self.first is None:
            self.first, self.avg = frame.copy(), frame.astype(np.float32)

        t0 = time.perf_counter()
        out["first-frame diff"] = cv2.absdiff(frame, self.first).max(axis=2) > THRESH
        t1 = time.perf_counter()
        out["running average"] = cv2.absdiff(frame, cv2.convertScaleAbs(self.avg)).max(axis=2) > THRESH
        cv2.accumulateWeighted(frame, self.avg, 0.01)
        t2 = time.perf_counter()
        label = self.mog.apply(frame)                # 0 background, 127 shadow, 255 foreground
        out["MOG2 raw"] = label > 0
        t3 = time.perf_counter()
        clean = cv2.medianBlur(np.where(label == 255, 255, 0).astype(np.uint8), 5)
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, self.kernel)
        out["MOG2 cleaned"] = clean > 0
        t4 = time.perf_counter()

        for name, dt in zip(METHODS, (t1 - t0, t2 - t1, t3 - t2, t4 - t2)):
            self.ms[name] += dt * 1000
        return out


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan


# ---------------------------------------------------------------- run
scores, curves, examples = {}, {}, {}
total_ms = dict.fromkeys(METHODS, 0.0)
for sc in SCENARIOS:
    runner = Methods()
    counts = {m: np.zeros(3) for m in METHODS}       # tp, fp, fn
    curves[sc] = {m: [] for m in METHODS}
    shadow_px = shadow_hit_raw = shadow_hit_clean = 0
    for t, (frame, gt, shadow) in enumerate(render(sc)):
        masks = runner.step(frame)
        for m, mask in masks.items():
            c = np.array([(mask & gt).sum(), (mask & ~gt).sum(), (~mask & gt).sum()])
            curves[sc][m].append(f1(*c))
            if t >= WARMUP:
                counts[m] += c
        if t >= WARMUP:
            shadow_px += shadow.sum()
            shadow_hit_raw += (masks["MOG2 raw"] & shadow).sum()
            shadow_hit_clean += (masks["MOG2 cleaned"] & shadow).sum()
        if t == EXAMPLE_FRAME:
            examples[sc] = (frame, gt, masks)
    scores[sc] = {m: (f1(*c), c[0] / (c[0] + c[1]), c[0] / (c[0] + c[2])) for m, c in counts.items()}
    for m in METHODS:
        total_ms[m] += runner.ms[m]
    print(f"{sc}: shadow pixels marked foreground: raw {shadow_hit_raw / shadow_px:.1%}, "
          f"cleaned {shadow_hit_clean / shadow_px:.1%}")

print(f"\nPixel F1 (precision / recall), frames {WARMUP}-{N - 1}")
print(f"{'method':<18}" + "".join(f"{s:>22}" for s in SCENARIOS) + f"{'ms/frame':>10}")
for m in METHODS:
    print(f"{m:<18}" + "".join("{:>8.3f} ({:.2f}/{:.2f})".format(*scores[s][m]) for s in SCENARIOS)
          + f"{total_ms[m] / (N * len(SCENARIOS)):>10.2f}")

# How fast does the parked car vanish? A pixel value joins the MOG2 background once
# its mode weight exceeds 1 - backgroundRatio = 0.1. The automatic learning rate is
# 1 / min(2 * frames seen, history), so early in a clip it is faster than 1 / history.
print("\nFrames until less than half of the parked car is still detected")
car_area = np.zeros((H, W), bool)
car_x = int(-40 + 3.6 * (PARK_FRAME - WARMUP))
car_area[155:186, car_x - 28:car_x + 29] = True


def vanish_time(history, method):
    runner = Methods(history)
    for t, (frame, _, _) in enumerate(render("stopped")):
        mask = runner.step(frame)[method]
        if t >= PARK_FRAME and mask[car_area].mean() < 0.5:
            return t - PARK_FRAME
    return None


def predicted_time(history):
    """Same quantity from the weight update w += rate * (1 - w), no video needed."""
    # the car needs 57 / 3.6 = 16 frames to cover its final area, so the median pixel
    # has already been covered for about 8 frames when the car stops
    t, w = PARK_FRAME - 8, 0.0
    while True:
        rate = 1 / min(2 * (t + 1), history)
        w += rate * (1 - w)
        if w > 0.1:
            return t - PARK_FRAME
        t += 1


print(f"running average (rate 0.01): {vanish_time(200, 'running average')}")
print(f"first-frame diff: {vanish_time(200, 'first-frame diff')} (None = never)")
for h in (100, 200, 500, 1000):
    print(f"MOG2 history={h:<5}: measured {vanish_time(h, 'MOG2 cleaned')}, predicted {predicted_time(h)}")

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(len(SCENARIOS), 7, figsize=(19, 11.2),
                         gridspec_kw={"width_ratios": [1] * 6 + [1.5]})
colors = ["#a0aec0", "#dd6b20", "#63b3ed", "#2b6cb0"]
for row, sc in zip(axes, SCENARIOS):
    frame, gt, masks = examples[sc]
    row[0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    row[1].imshow(gt, cmap="gray")
    for ax, m in zip(row[2:6], METHODS):
        ax.imshow(masks[m], cmap="gray", vmin=0, vmax=1)
        ax.set_xlabel(f"clip F1 {scores[sc][m][0]:.3f}", fontsize=9)
    for ax in row[:6]:
        ax.set_xticks([])
        ax.set_yticks([])
    row[0].set_ylabel(sc, fontsize=12)
    for m, c in zip(METHODS, colors):
        row[6].plot(curves[sc][m], color=c, lw=1.6, label=m)
    row[6].axvspan(0, WARMUP, color="k", alpha=0.07)
    row[6].set_ylim(0, 1.02)
    row[6].set_xlim(0, N)
    row[6].grid(alpha=0.3)
for ax, title in zip(axes[0], [f"frame {EXAMPLE_FRAME}", "ground truth", *METHODS, "F1 per frame (grey = warm-up)"]):
    ax.set_title(title, fontsize=10)
axes[0, 6].legend(fontsize=7, loc="lower right")
axes[-1, 6].set_xlabel("frame")
fig.suptitle("Day 018 - background subtraction on a generated video", fontsize=13)
fig.tight_layout()
fig.savefig("result.png", dpi=110)
print("\nsaved result.png")
