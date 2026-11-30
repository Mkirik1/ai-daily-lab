"""Day 003: K-means colour quantisation of an image.

We generate a colourful synthetic "photo" (smooth gradients, shapes and a bit of
noise), then compress its palette to k colours with K-means on RGB pixels.
For each k we measure reconstruction quality (PSNR) and how much smaller the
image becomes when stored as a palette + per-pixel index.
"""
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import MiniBatchKMeans

SIZE = 256
KS = [2, 4, 8, 16, 32, 64]
rng = np.random.default_rng(0)


def make_image():
    """Build a 256x256 RGB test image with gradients, shapes and noise."""
    y, x = np.mgrid[0:SIZE, 0:SIZE] / (SIZE - 1)
    img = np.stack([x, y, 1 - 0.5 * (x + y)], axis=-1) * 255  # sky-like gradient
    img = img.astype(np.float32)
    cv2.circle(img, (80, 90), 55, (250, 200, 40), -1)  # sun
    cv2.rectangle(img, (140, 140), (240, 240), (30, 120, 60), -1)  # green block
    pts = np.array([[10, 250], [90, 150], [170, 250]], np.int32)
    cv2.fillPoly(img, [pts], (150, 60, 160))  # purple mountain
    cv2.ellipse(img, (190, 60), (45, 22), 20, 0, 360, (230, 240, 250), -1)  # cloud
    img = cv2.GaussianBlur(img, (0, 0), 1.5)  # soften edges like a real photo
    img += rng.normal(0, 6, img.shape)  # sensor noise
    return np.clip(img, 0, 255).astype(np.uint8)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255.0**2 / mse)


def quantise(img, k):
    """Return the image re-coloured with k K-means cluster centres."""
    pixels = img.reshape(-1, 3).astype(np.float32)
    km = MiniBatchKMeans(n_clusters=k, random_state=0, n_init=3, batch_size=4096)
    labels = km.fit_predict(pixels)
    palette = np.clip(km.cluster_centers_, 0, 255).astype(np.uint8)
    return palette[labels].reshape(img.shape)


def main():
    img = make_image()
    n_unique = len(np.unique(img.reshape(-1, 3), axis=0))
    raw_bits = SIZE * SIZE * 24
    print(f"original: {n_unique} unique colours")
    print(f"{'k':>3} | {'PSNR dB':>7} | {'size %':>6} | {'time s':>6}")

    results = []
    for k in KS:
        t0 = time.perf_counter()
        q = quantise(img, k)
        dt = time.perf_counter() - t0
        # palette (k*24 bits) + one index of log2(k) bits per pixel
        bits = k * 24 + SIZE * SIZE * int(np.ceil(np.log2(k)))
        size_pct = 100 * bits / raw_bits
        p = psnr(img, q)
        results.append((k, q, p, size_pct, dt))
        print(f"{k:>3} | {p:7.2f} | {size_pct:6.1f} | {dt:6.2f}")

    # Figure: original + a few quantised versions, and the PSNR curve
    show = [2, 8, 32]
    fig = plt.figure(figsize=(14, 7))
    ax = fig.add_subplot(2, 4, 1)
    ax.imshow(img)
    ax.set_title(f"original ({n_unique} colours)")
    ax.axis("off")
    for i, k in enumerate(show):
        r = next(r for r in results if r[0] == k)
        ax = fig.add_subplot(2, 4, i + 2)
        ax.imshow(r[1])
        ax.set_title(f"k={k}  PSNR {r[2]:.1f} dB")
        ax.axis("off")
    ax = fig.add_subplot(2, 1, 2)
    ks = [r[0] for r in results]
    ax.plot(ks, [r[2] for r in results], "o-", color="#2a6fdb", label="PSNR (dB)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels(ks)
    ax.set_xlabel("number of colours k")
    ax.set_ylabel("PSNR (dB)")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(ks, [r[3] for r in results], "s--", color="#e07b39", label="size % of 24-bit")
    ax2.set_ylabel("size, % of raw 24-bit")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="center right")
    fig.suptitle("K-means colour quantisation: quality vs palette size")
    fig.tight_layout()
    fig.savefig("result.png", dpi=110)
    print("saved result.png")


if __name__ == "__main__":
    main()
