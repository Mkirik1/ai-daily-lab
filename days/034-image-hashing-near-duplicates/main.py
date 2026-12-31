"""Day 034: image hashing for near-duplicate detection.

Three classic perceptual hashes are implemented from scratch with NumPy/OpenCV
(64 bits each) and compared on generated images:

    * aHash  - 8x8 grey thumbnail, bit = pixel > mean
    * dHash  - 9x8 thumbnail, bit = pixel brighter than its right neighbour
    * pHash  - 32x32 thumbnail -> DCT, keep the 8x8 low-frequency block,
               bit = coefficient > median

Data: 200 random "scenes" (gradient background + random shapes). Each scene
gets 5 edited copies (JPEG re-encode, resize, brightness/contrast, blur + noise,
small crop) = near-duplicates. Pairs of *different* scenes are negatives.
We measure how well the Hamming distance separates the two groups
(ROC AUC) and the recall at a threshold that keeps false positives at <= 1%.

Saves result.png: example edits, distance histograms per hash, ROC curves.
"""
import time

import cv2
import matplotlib
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

rng = np.random.default_rng(34)
N_SCENES, SIZE = 200, 256


# ---------------------------------------------------------------- data
def make_scene():
    """Random colour gradient with 3-7 filled shapes."""
    c1, c2 = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
    t = np.linspace(0, 1, SIZE)[None, :, None]
    if rng.random() < 0.5:
        t = t.transpose(1, 0, 2)
    img = (c1 * (1 - t) + c2 * t).astype(np.float32)
    img = np.broadcast_to(img, (SIZE, SIZE, 3)).copy().astype(np.uint8)
    for _ in range(rng.integers(3, 8)):
        col = tuple(int(v) for v in rng.integers(0, 256, 3))
        x, y = (int(v) for v in rng.integers(20, SIZE - 20, 2))
        r = int(rng.integers(15, 60))
        kind = rng.integers(0, 3)
        if kind == 0:
            cv2.circle(img, (x, y), r, col, -1)
        elif kind == 1:
            cv2.rectangle(img, (x - r, y - r // 2), (x + r, y + r // 2), col, -1)
        else:
            pts = rng.integers(0, SIZE, (3, 2)).astype(np.int32)
            cv2.fillPoly(img, [pts], col)
    return img


def jpeg(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 25])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def resize(img):
    small = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def brightness(img):
    return cv2.convertScaleAbs(img, alpha=1.25, beta=-30)


def blur_noise(img):
    out = cv2.GaussianBlur(img, (5, 5), 1.5).astype(np.float32)
    out += rng.normal(0, 10, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def crop(img):
    m = int(SIZE * 0.06)  # cut 6% from each side, scale back up
    return cv2.resize(img[m:-m, m:-m], (SIZE, SIZE))


EDITS = {"JPEG q=25": jpeg, "resize 96px": resize, "brightness": brightness,
         "blur+noise": blur_noise, "crop 6%": crop}


# ---------------------------------------------------------------- hashes
def grey(img, w, h):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)


def ahash(img):
    g = grey(img, 8, 8)
    return (g > g.mean()).ravel()


def dhash(img):
    g = grey(img, 9, 8)
    return (g[:, 1:] > g[:, :-1]).ravel()


def phash(img):
    g = grey(img, 32, 32)
    low = cv2.dct(g)[:8, :8].ravel()
    return low > np.median(low[1:])  # median without the DC term


HASHES = {"aHash": ahash, "dHash": dhash, "pHash": phash}


def hamming(a, b):
    return int(np.count_nonzero(a != b))


# ---------------------------------------------------------------- experiment
scenes = [make_scene() for _ in range(N_SCENES)]
edited = {name: [f(s) for s in scenes] for name, f in EDITS.items()}

results, curves, hists = {}, {}, {}
for hname, hfun in HASHES.items():
    t0 = time.perf_counter()
    h_orig = [hfun(s) for s in scenes]
    h_edit = {e: [hfun(im) for im in ims] for e, ims in edited.items()}
    ms = (time.perf_counter() - t0) / (N_SCENES * (1 + len(EDITS))) * 1000

    pos = {e: np.array([hamming(h_orig[i], h_edit[e][i]) for i in range(N_SCENES)])
           for e in EDITS}
    # negatives: each original vs an edited copy of a different scene
    neg = np.array([hamming(h_orig[i], h_edit[e][j])
                    for e in EDITS for i in range(N_SCENES)
                    for j in rng.choice(N_SCENES, 3, replace=False) if j != i])
    pos_all = np.concatenate(list(pos.values()))

    y = np.r_[np.ones(len(pos_all)), np.zeros(len(neg))]
    score = -np.r_[pos_all, neg]  # smaller distance = more likely duplicate
    auc = roc_auc_score(y, score)
    fpr, tpr, _ = roc_curve(y, score)

    # largest threshold with false-positive rate <= 1 %
    thr = max(t for t in range(65) if np.mean(neg <= t) <= 0.01)
    recall = np.mean(pos_all <= thr)
    per_edit = {e: np.mean(d <= thr) for e, d in pos.items()}
    results[hname] = dict(auc=auc, thr=thr, recall=recall, fp=np.mean(neg <= thr),
                          pos_mean=pos_all.mean(), neg_mean=neg.mean(), ms=ms,
                          per_edit=per_edit)
    curves[hname] = (fpr, tpr)
    hists[hname] = (pos_all, neg)

# ---------------------------------------------------------------- report
print(f"{'hash':6} {'AUC':>6} {'thr':>4} {'recall':>7} {'FPR':>6} "
      f"{'d(dup)':>7} {'d(diff)':>8} {'ms/img':>7}")
for h, r in results.items():
    print(f"{h:6} {r['auc']:6.3f} {r['thr']:4d} {r['recall']:7.3f} {r['fp']:6.3f} "
          f"{r['pos_mean']:7.1f} {r['neg_mean']:8.1f} {r['ms']:7.3f}")
print("\nrecall at the 1%-FPR threshold, per edit:")
print("hash   " + " ".join(f"{e:>12}" for e in EDITS))
for h, r in results.items():
    print(f"{h:6} " + " ".join(f"{r['per_edit'][e]:12.3f}" for e in EDITS))

# ---------------------------------------------------------------- plot
fig = plt.figure(figsize=(15, 8.5))
gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.25])
ex = 0
row = [("original", scenes[ex])] + [(e, edited[e][ex]) for e in EDITS]
for k, (title, im) in enumerate(row):
    ax = fig.add_subplot(gs[0, k])
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    d = hamming(phash(scenes[ex]), phash(im))
    ax.set_title(f"{title}\npHash dist = {d}", fontsize=9)
    ax.axis("off")

colors = {"aHash": "#4C72B0", "dHash": "#DD8452", "pHash": "#55A868"}
bins = np.arange(0, 50, 1.5)
bottom = gs[1, :].subgridspec(1, 4, wspace=0.35)
for k, h in enumerate(HASHES):
    ax = fig.add_subplot(bottom[0, k])
    p, n = hists[h]
    ax.hist(n, bins=bins, alpha=0.6, color="grey", label="different", density=True)
    ax.hist(p, bins=bins, alpha=0.7, color=colors[h], label="near-dup", density=True)
    ax.axvline(results[h]["thr"] + 0.5, color="k", ls="--", lw=1)
    ax.set_title(f"{h}: AUC {results[h]['auc']:.3f}, recall@1%FPR "
                 f"{results[h]['recall']:.2f}", fontsize=9)
    ax.set_xlabel("Hamming distance (64 bits)")
    ax.set_ylabel("density" if k == 0 else "")
    ax.legend(fontsize=8)
# ROC curves in the last slot
ax = fig.add_subplot(bottom[0, 3])
for h, (fpr, tpr) in curves.items():
    ax.plot(fpr, tpr, color=colors[h], label=h)
ax.set_xscale("symlog", linthresh=0.01)
ax.set_xlim(0, 1)
ax.set_xlabel("false-positive rate")
ax.set_ylabel("recall")
ax.set_ylim(0.8, 1.005)
ax.set_title("ROC", fontsize=9)
ax.legend(fontsize=8)
fig.suptitle("Day 034 - perceptual hashes for near-duplicate detection", fontsize=12)
fig.tight_layout()
fig.savefig("result.png", dpi=120)
print("\nsaved result.png")
