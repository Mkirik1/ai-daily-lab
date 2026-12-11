"""Day 014: Contours and shape classification (circle / square / triangle).

Draw random shapes with OpenCV, find their contours, and classify each one
in two ways:
  1. a hand-written rule: polygon vertex count (approxPolyDP) + circularity
  2. a small random forest on contour features (circularity, solidity,
     extent, vertex count, log Hu moments)
Both are tested on clean images and on images with growing pixel noise.
"""
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier

CLASSES = ["circle", "square", "triangle"]
SIZE = 128
rng = np.random.default_rng(14)


def draw_shape(label, noise_std):
    """Return a grayscale image with one random shape, optionally noisy."""
    img = np.zeros((SIZE, SIZE), np.uint8)
    c = rng.uniform(44, 84, 2)
    r = rng.uniform(8, 34)          # small shapes are the hard ones
    angle = rng.uniform(0, 2 * np.pi)
    if label == 0:  # circle
        cv2.circle(img, (int(c[0]), int(c[1])), int(r), 255, -1)
    else:
        k = 4 if label == 1 else 3
        pts = [c + r * np.array([np.cos(angle + 2 * np.pi * i / k),
                                 np.sin(angle + 2 * np.pi * i / k)]) for i in range(k)]
        cv2.fillPoly(img, [np.array(pts, np.int32)], 255)
    if noise_std > 0:
        noisy = img.astype(np.float32) + rng.normal(0, noise_std, img.shape)
        img = np.clip(noisy, 0, 255).astype(np.uint8)
    return img


def main_contour(img):
    """Blur, Otsu-threshold, light opening, and return the largest contour."""
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(cnts, key=cv2.contourArea) if cnts else None


def features(cnt):
    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, True) + 1e-6
    circularity = 4 * np.pi * area / peri ** 2          # 1.0 for a perfect circle
    hull_area = cv2.contourArea(cv2.convexHull(cnt)) + 1e-6
    solidity = area / hull_area
    _, (w, h), _ = cv2.minAreaRect(cnt)
    extent = area / (w * h + 1e-6)                       # fill of the rotated box
    verts = len(cv2.approxPolyDP(cnt, 0.04 * peri, True))
    hu = cv2.HuMoments(cv2.moments(cnt)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    return np.r_[circularity, solidity, extent, verts, hu]


def rule_classify(f):
    """Classic textbook rule: 3 corners -> triangle, 4 -> square, else circle."""
    circularity, verts = f[0], f[3]
    if verts == 3:
        return 2
    if verts == 4 and circularity < 0.85:
        return 1
    return 0


def make_set(n_per_class, noise_std):
    X, y, imgs = [], [], []
    for label in range(3):
        for _ in range(n_per_class):
            img = draw_shape(label, noise_std)
            cnt = main_contour(img)
            X.append(features(cnt) if cnt is not None else np.zeros(11))
            y.append(label)
            imgs.append((img, cnt))
    return np.array(X), np.array(y), imgs


# Train the forest on a mix of clean and mildly noisy shapes.
Xtr, ytr = [], []
for s in (0, 60, 120):
    X, y, _ = make_set(200, s)
    Xtr.append(X); ytr.append(y)
Xtr, ytr = np.vstack(Xtr), np.concatenate(ytr)
rf = RandomForestClassifier(n_estimators=200, random_state=0).fit(Xtr, ytr)

noise_levels = [0, 40, 80, 120, 160, 200]
results = []
for s in noise_levels:
    X, y, imgs = make_set(300, s)
    rule_pred = np.array([rule_classify(f) for f in X])
    rf_pred = rf.predict(X)
    results.append((s, (rule_pred == y).mean(), (rf_pred == y).mean()))
    print(f"noise std {s:2d}: rule acc {results[-1][1]:.3f}  RF acc {results[-1][2]:.3f}")
    if s == 120:
        demo = (imgs, y, rule_pred, rf_pred)

# Per-class rule accuracy on clean shapes (where does the rule fail?)
Xc, yc, _ = make_set(300, 0)
rp = np.array([rule_classify(f) for f in Xc])
for k, name in enumerate(CLASSES):
    print(f"clean rule acc {name:8s}: {(rp[yc == k] == k).mean():.3f}")

# ---------- figure ----------
fig = plt.figure(figsize=(13, 5.5))
gs = fig.add_gridspec(3, 7, width_ratios=[1, 1, 1, 1, 1, 1, 3.2])
imgs, y, rule_pred, rf_pred = demo
idx = rng.choice(len(y), 18, replace=False)
for i, j in enumerate(idx):
    ax = fig.add_subplot(gs[i // 6, i % 6])
    img, cnt = imgs[j]
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if cnt is not None:
        cv2.drawContours(vis, [cnt], -1, (255, 60, 60), 2)
    ax.imshow(vis); ax.axis("off")
    ok = "✓" if rf_pred[j] == y[j] else "✗"
    ax.set_title(f"RF: {CLASSES[rf_pred[j]]} {ok}\nrule: {CLASSES[rule_pred[j]]}", fontsize=7)
ax = fig.add_subplot(gs[:, 6])
r = np.array(results)
ax.plot(r[:, 0], r[:, 1], "o-", label="rule (vertices + circularity)")
ax.plot(r[:, 0], r[:, 2], "s-", label="random forest (contour features)")
ax.set_xlabel("pixel noise std"); ax.set_ylabel("accuracy")
ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=8)
ax.set_title("Accuracy vs noise (900 shapes per level)")
fig.suptitle("Day 014: contour-based shape classification (examples at noise std 120)")
fig.tight_layout()
fig.savefig("result.png", dpi=120)
print("saved result.png")
