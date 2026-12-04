"""Day 007: Image augmentation gallery with OpenCV - and does it actually help?

Part 1: apply six common augmentations (flip, rotate, blur, noise, colour
jitter, all-combined) to a generated colour scene and show them as a gallery.

Part 2: measure the effect. Train the same classifier on a SMALL slice of the
scikit-learn digits (8x8) with and without augmented copies, then test it on
the clean test set and on a "shifted" test set (random rotation + noise + blur),
which mimics images taken under slightly different conditions.
"""
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

RNG = np.random.default_rng(7)


# ---------------------------------------------------------------- augmentations
def flip(img, rng):
    return cv2.flip(img, 1)  # horizontal mirror


def rotate(img, rng, max_deg=20):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-max_deg, max_deg), 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)


def blur(img, rng):
    k = int(rng.choice([3, 5]))
    return cv2.GaussianBlur(img, (k, k), 0)


def noise(img, rng, sigma=None):
    sigma = rng.uniform(8, 25) if sigma is None else sigma
    out = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def colour_jitter(img, rng):
    """Random brightness/contrast, plus hue/saturation shift for colour images."""
    alpha, beta = rng.uniform(0.7, 1.3), rng.uniform(-30, 30)
    out = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    if out.ndim == 3:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + rng.integers(-12, 13)) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.6, 1.4), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out


def combined(img, rng):
    for f in (rotate, colour_jitter, blur, noise):
        img = f(img, rng)
    return img


def make_scene(size=256):
    """A simple colourful scene: sky gradient, sun, house, asymmetric so flips show."""
    img = np.zeros((size, size, 3), np.uint8)
    for y in range(size):  # sky gradient (BGR)
        img[y] = (255 - y // 2, 200 - y // 3, 120)
    cv2.rectangle(img, (0, 190), (size, size), (40, 140, 40), -1)  # grass
    cv2.circle(img, (200, 55), 28, (0, 220, 255), -1)  # sun
    cv2.rectangle(img, (40, 120), (130, 200), (60, 60, 200), -1)  # house
    cv2.fillPoly(img, [np.array([(30, 120), (85, 75), (140, 120)])], (30, 30, 120))
    cv2.rectangle(img, (75, 160), (100, 200), (20, 70, 110), -1)  # door
    cv2.putText(img, "AI", (160, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3)
    return img


# ---------------------------------------------------------------- experiment
def to_u8(x):
    """digits pixels are 0..16 -> upscale to uint8 8x8 images."""
    return (x.reshape(-1, 8, 8) * 16).clip(0, 255).astype(np.uint8)


def digit_aug(img, rng):
    """Augmentation suited to digits: NO flip (a mirrored 2 is not a 2)."""
    img = rotate(img, rng, max_deg=15)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    img = colour_jitter(img, rng)
    return noise(img, rng, sigma=rng.uniform(0, 20))


def shift_test(img, rng):
    """'Harder' test conditions: rotation, blur and noise."""
    img = rotate(img, rng, max_deg=15)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return noise(img, rng, sigma=20)


def feats(imgs):
    return imgs.reshape(len(imgs), -1).astype(np.float32) / 255.0


def run_experiment(n_train=150, copies=5, seeds=5):
    X, y = load_digits(return_X_y=True)
    imgs = to_u8(X)
    rows = {"baseline": [], "augmented": []}
    for s in range(seeds):
        rng = np.random.default_rng(100 + s)
        tr_i, te_i, tr_y, te_y = train_test_split(imgs, y, train_size=n_train,
                                                  stratify=y, random_state=s)
        te_shift = np.stack([shift_test(im, rng) for im in te_i])
        aug_i = np.concatenate([tr_i] + [np.stack([digit_aug(im, rng) for im in tr_i])
                                         for _ in range(copies)])
        aug_y = np.concatenate([tr_y] * (copies + 1))
        for name, (Xi, yi) in {"baseline": (tr_i, tr_y), "augmented": (aug_i, aug_y)}.items():
            clf = SVC(C=10, gamma="scale").fit(feats(Xi), yi)
            rows[name].append((clf.score(feats(te_i), te_y),
                               clf.score(feats(te_shift), te_y), len(Xi)))
    return {k: np.array(v) for k, v in rows.items()}, imgs, te_shift


def main():
    t0 = time.time()
    scene = make_scene()
    augs = [("original", lambda im, r: im), ("flip", flip), ("rotate", rotate), ("blur", blur),
            ("noise", noise), ("colour jitter", colour_jitter), ("combined", combined)]
    gallery = [(name, f(scene.copy(), RNG)) for name, f in augs]

    res, imgs, te_shift = run_experiment()
    print(f"{'train set':<12}{'n':>6}{'clean acc':>12}{'shifted acc':>13}")
    for k, v in res.items():
        print(f"{k:<12}{int(v[0, 2]):>6}{v[:, 0].mean():>9.3f}±{v[:, 0].std():.3f}"
              f"{v[:, 1].mean():>9.3f}±{v[:, 1].std():.3f}")

    # ---- figure: gallery (top) + digit examples and accuracy chart (bottom)
    fig = plt.figure(figsize=(14, 7.5))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.25])
    for ax, (name, im) in zip(top.subplots(1, len(gallery)), gallery):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    top.suptitle("Day 007: OpenCV augmentation gallery and its effect on a small-data classifier")

    gs = bottom.add_gridspec(1, 2, width_ratios=[1.2, 1], wspace=0.25)
    rng = np.random.default_rng(1)
    sub = gs[0, 0].subgridspec(2, 6, hspace=0.08, wspace=0.05)
    for j in range(6):
        a = bottom.add_subplot(sub[0, j]); a.imshow(imgs[j], cmap="gray"); a.axis("off")
        b = bottom.add_subplot(sub[1, j]); b.imshow(digit_aug(imgs[j], rng), cmap="gray"); b.axis("off")
        if j == 0:
            a.set_title("digits: original (top) / augmented (bottom)", loc="left", fontsize=10)

    ax = bottom.add_subplot(gs[0, 1])
    xs = np.arange(2)
    for k, (name, v) in enumerate(res.items()):
        means, stds = v[:, :2].mean(0), v[:, :2].std(0)
        bars = ax.bar(xs + (k - 0.5) * 0.38, means, 0.36, yerr=stds, capsize=3,
                      label=f"{name} (n={int(v[0, 2])})", color=["#9aa5b1", "#2f6fdf"][k])
        for b, m, sd in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, m + sd + 0.01, f"{m:.3f}", ha="center", fontsize=9)
    ax.set_xticks(xs, ["clean test", "shifted test\n(rotate+blur+noise)"])
    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("SVM accuracy (mean of 5 splits)")
    ax.set_title("150 training digits: with vs without augmentation", fontsize=10)
    ax.legend(loc="lower left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    fig.savefig("result.png", dpi=130)
    print(f"saved result.png in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
