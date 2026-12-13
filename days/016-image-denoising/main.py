"""Day 016: Image denoising compared.

Gaussian blur, median, bilateral and non-local means (OpenCV) are applied to a
generated test image corrupted with two kinds of noise:
  * additive Gaussian noise (sigma = 25)
  * salt-and-pepper (impulse) noise (10% of pixels)
Quality is measured with PSNR and SSIM against the clean image; runtime too.
"""
import time

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(16)


def make_clean_image(size=256):
    """Synthetic grayscale scene: smooth gradient, flat shapes, sharp edges, text, fine stripes."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    img = 60 + 80 * xx / size + 30 * np.sin(yy / 40.0)          # smooth background
    img = img.astype(np.uint8)
    cv2.rectangle(img, (20, 20), (100, 90), 220, -1)
    cv2.circle(img, (180, 70), 45, 30, -1)
    pts = np.array([[40, 230], [120, 130], [150, 230]], np.int32)
    cv2.fillPoly(img, [pts], 190)
    for i in range(8):                                           # fine stripes (texture)
        x = 165 + i * 10
        cv2.line(img, (x, 140), (x, 240), 240 if i % 2 else 20, 3)
    cv2.putText(img, "AI 016", (25, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 250, 2, cv2.LINE_AA)
    return img


def add_gaussian(img, sigma=25.0):
    noisy = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper(img, amount=0.10):
    noisy = img.copy()
    mask = rng.random(img.shape)
    noisy[mask < amount / 2] = 0
    noisy[(mask >= amount / 2) & (mask < amount)] = 255
    return noisy


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255.0 ** 2 / mse)


def ssim(a, b):
    """Standard SSIM (Wang et al. 2004) with an 11x11 Gaussian window, sigma 1.5."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a ** 2
    var_b = blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return float(s.mean())


# Each method: name -> function(noisy) -> denoised. Parameters are fixed, typical values.
METHODS = {
    "Gaussian 5x5": lambda x: cv2.GaussianBlur(x, (5, 5), 1.2),
    "Median 5x5": lambda x: cv2.medianBlur(x, 5),
    "Bilateral": lambda x: cv2.bilateralFilter(x, 9, 75, 75),
    "Non-local means": lambda x: cv2.fastNlMeansDenoising(x, None, h=25, templateWindowSize=7, searchWindowSize=21),
}


def timed(fn, x, repeats=5):
    t0 = time.perf_counter()
    for _ in range(repeats):
        out = fn(x)
    return out, (time.perf_counter() - t0) / repeats * 1000


def main():
    clean = make_clean_image()
    noises = {"Gaussian σ=25": add_gaussian(clean), "Salt & pepper 10%": add_salt_pepper(clean)}

    results = {}   # (noise, method) -> (psnr, ssim, ms, image)
    for nname, noisy in noises.items():
        results[(nname, "Noisy input")] = (psnr(clean, noisy), ssim(clean, noisy), 0.0, noisy)
        for mname, fn in METHODS.items():
            out, ms = timed(fn, noisy)
            results[(nname, mname)] = (psnr(clean, out), ssim(clean, out), ms, out)

    # Print a markdown-ready table.
    print("| Method | Gaussian: PSNR | Gaussian: SSIM | S&P: PSNR | S&P: SSIM | Time (Gaussian input), ms |")
    print("|---|---|---|---|---|---|")
    g, sp = list(noises)
    for m in ["Noisy input"] + list(METHODS):
        rg, rs = results[(g, m)], results[(sp, m)]
        print(f"| {m} | {rg[0]:.2f} | {rg[1]:.3f} | {rs[0]:.2f} | {rs[1]:.3f} | {rg[2]:.1f} |")

    # Figure: rows = noise types, columns = clean / noisy / 4 methods.
    cols = ["Noisy input"] + list(METHODS)
    fig, axes = plt.subplots(2, len(cols) + 1, figsize=(3 * (len(cols) + 1), 7.4))
    for r, nname in enumerate(noises):
        axes[r, 0].imshow(clean, cmap="gray", vmin=0, vmax=255)
        axes[r, 0].set_title("Clean")
        axes[r, 0].set_ylabel(nname, fontsize=12)
        for c, m in enumerate(cols, start=1):
            p, s, _, im = results[(nname, m)]
            axes[r, c].imshow(im, cmap="gray", vmin=0, vmax=255)
            axes[r, c].set_title(f"{m}\nPSNR {p:.1f} dB · SSIM {s:.2f}", fontsize=9)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Day 016 — image denoising: Gaussian vs median vs bilateral vs non-local means")
    fig.tight_layout()
    fig.savefig("result.png", dpi=110)
    print("saved result.png")


if __name__ == "__main__":
    main()
