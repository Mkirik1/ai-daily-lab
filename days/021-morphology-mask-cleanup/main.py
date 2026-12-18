"""Day 021: Morphological operations for cleaning a binary mask.

A synthetic "parts on a conveyor" scene is rendered with a known
ground-truth mask: round, square and elongated parts plus one thin bracket
(4 px wide) that a careless cleanup could erase. The grey image gets uneven
lighting, sensor noise, dust specks and a few dark pits on the parts, and is
thresholded with Otsu -> a realistic dirty mask (specks outside, holes inside,
ragged edges).

Cleanup pipelines compared (all with an elliptical kernel):
  raw                : Otsu mask as is
  median 5x5         : median filter on the mask
  opening            : erode then dilate (removes specks, keeps holes)
  closing            : dilate then erode (fills holes, keeps specks)
  open -> close      : both, the classic recipe
  open -> close + CC : plus connected-component area filter and hole filling
Scored against the ground truth by IoU, object-count error and how much of
the thin bracket survives. Results are averaged over several seeds and noise
levels; a kernel-size sweep shows the trade-off between cleaning and erasing.
"""
import time

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

W, H = 400, 300
SEEDS = range(5)
NOISE_LEVELS = [25, 45, 65]          # sensor noise std (grey levels)
K = 5                                # default kernel size
MIN_AREA = 150                       # component area filter (px)
SWEEP = [3, 5, 7, 9, 11, 13, 15]


def kernel(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


# ---------------------------------------------------------------- scene
def make_scene(seed, noise):
    """Return (dirty mask, true mask, bracket mask, true object count, grey img)."""
    rng = np.random.default_rng(seed)
    truth = np.zeros((H, W), np.uint8)
    n_obj = 0
    # random non-overlapping parts on a grid of cells
    cells = [(cx, cy) for cx in range(60, W - 40, 95) for cy in range(55, H - 40, 95)]
    rng.shuffle(cells)
    for cx, cy in cells[:8]:
        cx += int(rng.integers(-10, 11)); cy += int(rng.integers(-10, 11))
        kind = rng.integers(3)
        if kind == 0:
            cv2.circle(truth, (cx, cy), int(rng.integers(18, 32)), 255, -1)
        elif kind == 1:
            s = int(rng.integers(16, 28))
            box = cv2.boxPoints(((cx, cy), (2 * s, 2 * s), float(rng.uniform(0, 90))))
            cv2.fillPoly(truth, [box.astype(np.int32)], 255)
        else:
            cv2.ellipse(truth, (cx, cy), (int(rng.integers(30, 40)), int(rng.integers(9, 14))),
                        float(rng.uniform(0, 180)), 0, 360, 255, -1)
        n_obj += 1
    # thin L-shaped bracket, 4 px wide, in a free cell
    bx, by = cells[8]
    bracket = np.zeros_like(truth)
    cv2.line(bracket, (bx - 30, by - 25), (bx - 30, by + 25), 255, 4)
    cv2.line(bracket, (bx - 30, by + 25), (bx + 30, by + 25), 255, 4)
    truth |= bracket
    n_obj += 1

    # grey image: bright parts on dark belt, uneven light, noise, dust, pits
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    light = 1.0 + 0.25 * np.sin(xx / W * np.pi) - 0.15 * (yy / H)
    img = np.where(truth > 0, 165.0, 85.0) * light
    for _ in range(25):                      # dark pits on the parts
        cv2.circle(img, (int(rng.integers(W)), int(rng.integers(H))), int(rng.integers(2, 5)), 70, -1)
    img = np.where(truth > 0, img, 85.0 * light)   # pits only on parts
    for _ in range(60):                      # bright dust on the belt
        cv2.circle(img, (int(rng.integers(W)), int(rng.integers(H))), int(rng.integers(1, 4)), 200, -1)
    img = img + rng.normal(0, noise, img.shape)
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0)
    _, dirty = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return dirty, truth, bracket, n_obj, img


# ---------------------------------------------------------------- cleanup
def fill_holes(m):
    """Fill background regions not connected to the image border."""
    ff = m.copy()
    mask = np.zeros((H + 2, W + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 255)
    return m | cv2.bitwise_not(ff)


def area_filter(m, min_area):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return (keep[lab] * 255).astype(np.uint8)


def clean(m, method, k=K):
    ker = kernel(k)
    if method == "raw":
        return m
    if method == "median 5x5":
        return cv2.medianBlur(m, 5)
    if method == "opening":
        return cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
    if method == "closing":
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
    oc = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, ker), cv2.MORPH_CLOSE, ker)
    if method == "open -> close":
        return oc
    if method == "open -> close + CC":
        return fill_holes(area_filter(oc, MIN_AREA))
    raise ValueError(method)


METHODS = ["raw", "median 5x5", "opening", "closing", "open -> close", "open -> close + CC"]


def score(pred, truth, bracket, n_obj):
    p, t = pred > 0, truth > 0
    iou = (p & t).sum() / (p | t).sum()
    n_found = cv2.connectedComponents(pred, connectivity=8)[0] - 1
    br = bracket > 0
    keep = (p & br).sum() / br.sum()
    return iou, abs(n_found - n_obj), keep


# ---------------------------------------------------------------- run
t0 = time.time()
res = {m: {s: [] for s in NOISE_LEVELS} for m in METHODS}
for noise in NOISE_LEVELS:
    for seed in SEEDS:
        dirty, truth, bracket, n_obj, _ = make_scene(seed, noise)
        for m in METHODS:
            res[m][noise].append(score(clean(dirty, m), truth, bracket, n_obj))

print(f"Mean over {len(SEEDS)} scenes; kernel {K}x{K}, area filter {MIN_AREA}px")
print(f"{'method':22s}" + "".join(f"  IoU@{s:<3d}" for s in NOISE_LEVELS) + "  |count err| bracket kept")
summary = {}
for m in METHODS:
    ious = [np.mean([r[0] for r in res[m][s]]) for s in NOISE_LEVELS]
    allr = [r for s in NOISE_LEVELS for r in res[m][s]]
    cnt = np.mean([r[1] for r in allr]); keep = np.mean([r[2] for r in allr])
    summary[m] = (ious, cnt, keep)
    print(f"{m:22s}" + "".join(f"  {v:7.3f}" for v in ious) + f"  {cnt:10.1f}  {keep:8.2f}")

# kernel-size sweep for the full pipeline at the middle noise level
sweep = []
mid = NOISE_LEVELS[1]
for k in SWEEP:
    rows = []
    for seed in SEEDS:
        dirty, truth, bracket, n_obj, _ = make_scene(seed, mid)
        rows.append(score(clean(dirty, "open -> close + CC", k), truth, bracket, n_obj))
    sweep.append(np.mean(rows, axis=0))
    print(f"k={k:2d}: IoU {sweep[-1][0]:.3f}  |count err| {sweep[-1][1]:.1f}  bracket kept {sweep[-1][2]:.2f}")
sweep = np.array(sweep)
print(f"done in {time.time() - t0:.1f}s")

# ---------------------------------------------------------------- figure
dirty, truth, bracket, n_obj, img = make_scene(0, mid)
fig = plt.figure(figsize=(15, 9))
panels = [("grey image (noise 45)", img), ("ground truth", truth)] + \
         [(m, clean(dirty, m)) for m in METHODS]
for i, (name, im) in enumerate(panels):
    ax = fig.add_subplot(3, 4, i + 1)
    if name not in ("grey image (noise 45)", "ground truth"):
        iou = score(im, truth, bracket, n_obj)[0]
        # colour: white = correct, red = false positive, blue = missed
        rgb = np.zeros((H, W, 3), np.uint8)
        p, t = im > 0, truth > 0
        rgb[p & t] = 255; rgb[p & ~t] = (230, 40, 40); rgb[~p & t] = (40, 110, 255)
        ax.imshow(rgb); name = f"{name}\nIoU {iou:.3f}"
    else:
        ax.imshow(im, cmap="gray")
    ax.set_title(name, fontsize=10); ax.axis("off")

ax = fig.add_subplot(3, 4, (9, 10))
x = np.arange(len(METHODS)); w = 0.26
for j, s in enumerate(NOISE_LEVELS):
    ax.bar(x + (j - 1) * w, [summary[m][0][j] for m in METHODS], w, label=f"noise {s}")
ax.set_xticks(x); ax.set_xticklabels([m.replace(" + ", "\n+ ") for m in METHODS], fontsize=8)
ax.set_ylim(0.3, 1.08); ax.set_ylabel("IoU vs ground truth"); ax.legend(fontsize=8, loc="upper center", ncol=3)
ax.set_title("Mask IoU by method (mean of 5 scenes)", fontsize=10)

ax = fig.add_subplot(3, 4, (11, 12))
ax.plot(SWEEP, sweep[:, 0], "o-", label="IoU (whole mask)")
ax.plot(SWEEP, sweep[:, 2], "s-", label="thin bracket kept")
ax.set_xlabel("kernel size (px)"); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
ax2 = ax.twinx(); ax2.plot(SWEEP, sweep[:, 1], "^--", color="tab:red", label="|object count error|")
ax2.set_ylabel("|object count error|", color="tab:red")
ax.legend(loc="center left", fontsize=8); ax2.legend(loc="center right", fontsize=8)
ax.set_title(f"Kernel size sweep, open -> close + CC (noise {mid})", fontsize=10)
fig.suptitle("Day 021: cleaning a binary mask with morphology  (white = correct, red = false positive, blue = missed)")
fig.tight_layout()
fig.savefig("result.png", dpi=110)
print("saved result.png")
