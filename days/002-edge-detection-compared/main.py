"""Day 002: Sobel vs Canny vs Laplacian edge detection on a synthetic scene.

We draw a scene with known shapes, so we know exactly where the true edges are.
Then we add Gaussian noise at several levels and score each detector with an
edge F1 score (a predicted edge pixel counts as correct if a true edge lies
within 2 px, and vice versa).
"""
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SIZE = 256
TOL = 2  # pixel tolerance for matching edges
NOISE_LEVELS = [0, 10, 25, 40]  # std of Gaussian noise (0..255 scale)


def make_scene():
    """Return a grayscale scene and a binary mask of its true edges."""
    labels = np.zeros((SIZE, SIZE), np.uint8)
    cv2.rectangle(labels, (20, 30), (110, 120), 1, -1)
    cv2.circle(labels, (180, 80), 45, 2, -1)
    pts = np.array([[60, 230], [130, 150], [200, 230]], np.int32)
    cv2.fillPoly(labels, [pts], 3)
    cv2.ellipse(labels, (200, 190), (35, 20), 30, 0, 360, 4, -1)
    intensity = np.array([60, 200, 140, 230, 110], np.uint8)
    img = intensity[labels]
    # True edges: pixels whose 4-neighbourhood contains a different region label.
    gt = np.zeros_like(labels, bool)
    gt[:-1, :] |= labels[:-1, :] != labels[1:, :]
    gt[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    return img, gt


def sobel(img):
    blur = cv2.GaussianBlur(img, (5, 5), 1.2)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    return mag > 0.25 * mag.max()


def canny(img):
    blur = cv2.GaussianBlur(img, (5, 5), 1.2)
    return cv2.Canny(blur, 50, 120) > 0  # fixed hysteresis thresholds


def laplacian(img):
    blur = cv2.GaussianBlur(img, (5, 5), 1.2)
    lap = np.abs(cv2.Laplacian(blur, cv2.CV_32F, ksize=3))
    return lap > 0.25 * lap.max()


DETECTORS = {"Sobel": sobel, "Canny": canny, "Laplacian": laplacian}


def edge_f1(pred, gt):
    """F1 with a pixel tolerance, using dilation for matching."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TOL + 1, 2 * TOL + 1))
    gt_d = cv2.dilate(gt.astype(np.uint8), k) > 0
    pred_d = cv2.dilate(pred.astype(np.uint8), k) > 0
    precision = (pred & gt_d).sum() / max(pred.sum(), 1)
    recall = (gt & pred_d).sum() / max(gt.sum(), 1)
    return 2 * precision * recall / max(precision + recall, 1e-9), precision, recall


def main():
    rng = np.random.default_rng(0)
    clean, gt = make_scene()
    results = {name: [] for name in DETECTORS}
    outputs = {}
    timings = {name: 0.0 for name in DETECTORS}
    for sigma in NOISE_LEVELS:
        noisy = np.clip(clean + rng.normal(0, sigma, clean.shape), 0, 255).astype(np.uint8)
        outputs[sigma] = {"input": noisy}
        for name, fn in DETECTORS.items():
            t0 = time.perf_counter()
            for _ in range(50):
                pred = fn(noisy)
            timings[name] += (time.perf_counter() - t0) / 50
            f1, p, r = edge_f1(pred, gt)
            results[name].append((f1, p, r))
            outputs[sigma][name] = pred

    print(f"{'Detector':<10}" + "".join(f"  F1@s={s:<3}" for s in NOISE_LEVELS) + "  ms/img")
    for name in DETECTORS:
        f1s = "".join(f"  {r[0]:8.3f}" for r in results[name])
        print(f"{name:<10}{f1s}  {1000 * timings[name] / len(NOISE_LEVELS):6.2f}")
    for name in DETECTORS:
        p, r = results[name][-1][1:]
        print(f"{name} at sigma={NOISE_LEVELS[-1]}: precision={p:.3f} recall={r:.3f}")

    # Figure: top rows = detector outputs at sigma 10 and 40, bottom = F1 vs noise.
    fig = plt.figure(figsize=(13, 9))
    cols = ["input"] + list(DETECTORS)
    for row, sigma in enumerate([10, 40]):
        for c, key in enumerate(cols):
            ax = fig.add_subplot(3, 4, row * 4 + c + 1)
            ax.imshow(outputs[sigma][key], cmap="gray")
            ax.set_title(f"{key} (noise σ={sigma})", fontsize=10)
            ax.axis("off")
    ax = fig.add_subplot(3, 1, 3)
    for name in DETECTORS:
        ax.plot(NOISE_LEVELS, [r[0] for r in results[name]], marker="o", label=name)
    ax.set_xlabel("Gaussian noise σ")
    ax.set_ylabel(f"Edge F1 (±{TOL} px)")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("result.png", dpi=110)
    print("saved result.png")


if __name__ == "__main__":
    main()
