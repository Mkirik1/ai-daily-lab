"""Day 030: sliding-window object detection with HOG + linear SVM (toy).

Target object: a "ring" (circle outline) of random size, thickness and contrast.
Clutter: filled squares, triangles, lines and noise, which also have strong edges.
We train a linear SVM on HOG features of 32x32 patches, then slide it over whole
synthetic scenes at several scales, apply non-maximum suppression and measure
precision / recall / average precision at IoU >= 0.5.
"""
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog
from sklearn.metrics import average_precision_score
from sklearn.svm import LinearSVC

rng = np.random.default_rng(30)
WIN = 32  # detection window (pixels)
SCENE = 192  # scene side (pixels)


# ---------------------------------------------------------------- data synthesis
def background(h, w):
    """Smooth gradient + Gaussian noise, values in [0, 255]."""
    gx = np.linspace(0, 1, w)[None, :] * rng.uniform(-60, 60)
    gy = np.linspace(0, 1, h)[:, None] * rng.uniform(-60, 60)
    img = 110 + gx + gy + rng.normal(0, 12, (h, w))
    return img


def draw_ring(img, cx, cy, r):
    val = float(np.clip(img[int(cy), int(cx)] + rng.choice([-1, 1]) * rng.uniform(70, 120), 0, 255))
    cv2.circle(img, (int(cx), int(cy)), int(r), val, int(rng.integers(2, 4)), lineType=cv2.LINE_AA)


def draw_clutter(img, n):
    h, w = img.shape
    for _ in range(n):
        val = float(rng.uniform(0, 255))
        kind = rng.integers(0, 3)
        x, y = rng.integers(0, w), rng.integers(0, h)
        s = int(rng.integers(6, 22))
        if kind == 0:  # filled square
            cv2.rectangle(img, (int(x), int(y)), (int(x + s), int(y + s)), val, -1)
        elif kind == 1:  # filled triangle
            pts = np.array([[x, y], [x + s, y], [x + s // 2, y - s]], np.int32)
            cv2.fillPoly(img, [pts], val)
        else:  # line
            x2, y2 = x + rng.integers(-30, 30), y + rng.integers(-30, 30)
            cv2.line(img, (int(x), int(y)), (int(x2), int(y2)), val, int(rng.integers(1, 4)))


def features(patch):
    return hog(patch, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)


def make_patches(n_pos, n_neg):
    """Positive: centred ring filling most of the window. Negative: clutter or empty."""
    X, y = [], []
    for _ in range(n_pos):
        p = background(WIN, WIN)
        draw_clutter(p, int(rng.integers(0, 2)))
        c = WIN / 2 + rng.uniform(-2, 2, 2)
        draw_ring(p, c[0], c[1], rng.uniform(10, 14))
        X.append(features(np.clip(p, 0, 255) / 255))
        y.append(1)
    for _ in range(n_neg):
        p = background(WIN, WIN)
        draw_clutter(p, int(rng.integers(0, 4)))
        if rng.random() < 0.3:  # hard negative: ring present but badly off-centre / wrong size
            draw_ring(p, rng.uniform(-4, 4) + rng.choice([4, 28]), rng.uniform(4, 28), rng.uniform(4, 8))
        X.append(features(np.clip(p, 0, 255) / 255))
        y.append(0)
    return np.array(X), np.array(y)


def make_scene():
    """Scene with 2-4 non-overlapping rings of radius 10-28 plus clutter; returns image + boxes."""
    img = background(SCENE, SCENE)
    draw_clutter(img, 25)
    boxes = []
    for _ in range(int(rng.integers(2, 5))):
        for _try in range(50):
            r = rng.uniform(10, 28)
            cx, cy = rng.uniform(r + 3, SCENE - r - 3, 2)
            if all(np.hypot(cx - (b[0] + b[2]) / 2, cy - (b[1] + b[3]) / 2) > r + (b[2] - b[0]) / 2 + 6 for b in boxes):
                draw_ring(img, cx, cy, r)
                # ground-truth box drawn at the same scale as training windows (ring fills ~3/4)
                half = r * WIN / 24
                boxes.append([cx - half, cy - half, cx + half, cy + half])
                break
    return np.clip(img, 0, 255) / 255, np.array(boxes)


# ---------------------------------------------------------------- detection
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def nms(boxes, scores, thr=0.3):
    keep = []
    for i in np.argsort(-scores):
        if all(iou(boxes[i], boxes[j]) < thr for j in keep):
            keep.append(i)
    return keep


def detect(clf, img, scales=(1.2, 1.0, 0.84, 0.71, 0.6, 0.5, 0.42), step=4, min_score=-0.5):
    """Image pyramid + sliding window; returns boxes in original coords and SVM scores."""
    boxes, scores = [], []
    for s in scales:
        im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        coords, feats = [], []
        for y0 in range(0, im.shape[0] - WIN + 1, step):
            for x0 in range(0, im.shape[1] - WIN + 1, step):
                feats.append(features(im[y0:y0 + WIN, x0:x0 + WIN]))
                coords.append((x0, y0))
        sc = clf.decision_function(np.array(feats))
        for (x0, y0), v in zip(coords, sc):
            if v > min_score:
                boxes.append([x0 / s, y0 / s, (x0 + WIN) / s, (y0 + WIN) / s])
                scores.append(v)
    boxes, scores = np.array(boxes), np.array(scores)
    if len(boxes) == 0:
        return boxes, scores
    k = nms(boxes, scores)
    return boxes[k], scores[k]


def evaluate(dets, gts, thr):
    """Greedy matching at IoU>=0.5; returns labels/scores for AP and P/R at a score threshold."""
    all_scores, all_tp, n_gt = [], [], 0
    tp_thr = fp_thr = 0
    for (b, s), g in zip(dets, gts):
        n_gt += len(g)
        used = set()
        for i in np.argsort(-s):
            best, bj = 0, -1
            for j, gb in enumerate(g):
                if j not in used and iou(b[i], gb) > best:
                    best, bj = iou(b[i], gb), j
            hit = best >= 0.5
            if hit:
                used.add(bj)
            all_scores.append(s[i])
            all_tp.append(int(hit))
            if s[i] >= thr:
                tp_thr += hit
                fp_thr += not hit
    all_scores, all_tp = np.array(all_scores), np.array(all_tp)
    # AP over detections, scaled by recall ceiling (missed GTs never get a score)
    ap = average_precision_score(all_tp, all_scores) * all_tp.sum() / n_gt
    return ap, tp_thr / max(tp_thr + fp_thr, 1), tp_thr / n_gt, fp_thr


# ---------------------------------------------------------------- main
t0 = time.time()
Xtr, ytr = make_patches(1500, 4500)
Xva, yva = make_patches(500, 1500)
clf = LinearSVC(C=0.1, max_iter=5000).fit(Xtr, ytr)
patch_acc = (clf.predict(Xva) == yva).mean()
t_train = time.time() - t0
print(f"HOG dim {Xtr.shape[1]}, patch accuracy {patch_acc:.3f}, train {t_train:.2f}s")

scenes = [make_scene() for _ in range(40)]
t0 = time.time()
dets = [detect(clf, img) for img, _ in scenes]
t_det = (time.time() - t0) / len(scenes)
gts = [g for _, g in scenes]

rows = []
for thr in (0.0, 0.5, 1.0):
    ap, p, r, fp = evaluate(dets, gts, thr)
    rows.append((thr, p, r, fp))
    print(f"score>={thr:.1f}: precision {p:.3f}, recall {r:.3f}, false positives {fp}")
print(f"AP@0.5 {ap:.3f}, {sum(len(g) for g in gts)} rings in {len(scenes)} scenes, {t_det * 1000:.0f} ms/scene")

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
w = clf.coef_.reshape(3, 3, 2, 2, 9)  # blocks_y, blocks_x, cells, cells, orientations
axes[0].imshow(np.clip(w, 0, None).sum(axis=(2, 3, 4)), cmap="viridis")
axes[0].set_title("Positive SVM weight per HOG block")
axes[0].axis("off")
for ax, (img, g), (b, s) in zip(axes[1:], scenes[:3], dets[:3]):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    for gb in g:
        ax.add_patch(plt.Rectangle(gb[:2], gb[2] - gb[0], gb[3] - gb[1], fill=False, ec="lime", lw=1.5, ls="--"))
    for bb, sc in zip(b, s):
        if sc >= 0.5:
            ax.add_patch(plt.Rectangle(bb[:2], bb[2] - bb[0], bb[3] - bb[1], fill=False, ec="red", lw=1.5))
            ax.text(bb[0], bb[1] - 2, f"{sc:.1f}", color="red", fontsize=8)
    ax.set_title("green = truth, red = detection (score ≥ 0.5)")
    ax.axis("off")
fig.suptitle(f"HOG + linear SVM sliding window: AP@0.5 = {ap:.3f}, {t_det * 1000:.0f} ms per {SCENE}×{SCENE} scene")
fig.tight_layout()
fig.savefig("result.png", dpi=110)
print("saved result.png")
