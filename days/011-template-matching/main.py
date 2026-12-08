"""Day 011: Template matching - find a pattern in an image.

We generate cluttered grayscale scenes with OpenCV, paste a known pattern at a
random position, then ask cv2.matchTemplate to find it again under four kinds of
distortion: Gaussian noise, brightness/contrast change, and scale change.
We compare the three normalised methods (SQDIFF_NORMED, CCORR_NORMED,
CCOEFF_NORMED) plus a simple multi-scale search for the scale case.
A hit = predicted top-left corner within 4 px of the truth.
"""
import time

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(11)
H, W = 240, 320
TOL = 4  # px tolerance for a correct hit
TRIALS = 60

METHODS = {
    "SQDIFF_NORMED": cv2.TM_SQDIFF_NORMED,
    "CCORR_NORMED": cv2.TM_CCORR_NORMED,
    "CCOEFF_NORMED": cv2.TM_CCOEFF_NORMED,
}


def make_template():
    """A low-contrast 40x40 pattern: ring + cross + small square (asymmetric)."""
    t = np.full((40, 40), 95, np.uint8)
    cv2.circle(t, (20, 20), 14, 140, 2)
    cv2.line(t, (6, 20), (34, 20), 125, 1)
    cv2.line(t, (20, 6), (20, 34), 125, 1)
    cv2.rectangle(t, (26, 4), (35, 13), 150, -1)
    return t


def make_decoy(template):
    """Near-miss distractor: same ring and cross, but the square sits bottom-left."""
    d = template.copy()
    d[4:14, 26:36] = 95
    cv2.rectangle(d, (4, 26), (13, 35), 150, -1)
    return d


def make_scene(template):
    """Blurry background, random shapes, 3 look-alike decoys and the true pattern."""
    img = cv2.GaussianBlur(RNG.integers(40, 140, (H, W)).astype(np.uint8), (0, 0), 6)
    for _ in range(25):
        c = int(RNG.integers(80, 255))
        x, y = int(RNG.integers(0, W)), int(RNG.integers(0, H))
        kind = RNG.integers(3)
        if kind == 0:
            cv2.circle(img, (x, y), int(RNG.integers(8, 20)), c, int(RNG.integers(1, 4)))
        elif kind == 1:
            cv2.rectangle(img, (x, y), (x + int(RNG.integers(8, 30)), y + int(RNG.integers(8, 30))), c, -1)
        else:
            cv2.line(img, (x, y), (int(RNG.integers(0, W)), int(RNG.integers(0, H))), c, 2)
    th, tw = template.shape
    decoy = make_decoy(template)
    for _ in range(3):  # three look-alike decoys
        dx, dy = int(RNG.integers(0, W - tw)), int(RNG.integers(0, H - th))
        img[dy:dy + th, dx:dx + tw] = decoy
    x0, y0 = int(RNG.integers(0, W - tw)), int(RNG.integers(0, H - th))
    img[y0:y0 + th, x0:x0 + tw] = template
    return img, (x0, y0)


def locate(scene, template, method):
    res = cv2.matchTemplate(scene, template, method)
    mn, mx, mn_loc, mx_loc = cv2.minMaxLoc(res)
    return mn_loc if method == cv2.TM_SQDIFF_NORMED else mx_loc


def multiscale_locate(scene, template, scales=np.linspace(0.6, 1.5, 19)):
    """Resize the template over a range of scales, keep the best CCOEFF score."""
    best = (-2, None, 1.0)
    for s in scales:
        t = cv2.resize(template, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        if t.shape[0] >= scene.shape[0] or t.shape[1] >= scene.shape[1]:
            continue
        res = cv2.matchTemplate(scene, t, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best[0]:
            best = (mx, loc, s)
    return best[1], best[2]


# --- distortions applied to the whole scene (the pattern lives inside it) ---
def add_noise(img, sigma):
    return np.clip(img + RNG.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def lighting(img, kind):
    """Global and non-uniform illumination changes."""
    f = img.astype(np.float32)
    ramp = np.linspace(0.35, 1.65, img.shape[1])[None, :]
    if kind == "none":
        out = f
    elif kind == "darker x0.5":
        out = f * 0.5
    elif kind == "offset +70":
        out = f + 70
    elif kind == "gamma 2.0":
        out = 255 * (f / 255) ** 2.0
    elif kind == "gradient x":
        out = f * ramp
    elif kind == "gradient + offset":
        out = f * ramp + 60 * (1 - ramp)
    return np.clip(out, 0, 255).astype(np.uint8)


def run():
    template = make_template()
    noise_levels = [0, 30, 60, 90, 120, 150]
    gains = ["none", "darker x0.5", "offset +70", "gamma 2.0", "gradient x", "gradient + offset"]
    scales = [0.7, 0.85, 1.0, 1.15, 1.3]

    noise_acc = {m: [] for m in METHODS}
    light_acc = {m: [] for m in METHODS}
    scale_acc = {"CCOEFF single-scale": [], "CCOEFF multi-scale": []}
    t_single, t_multi = [], []

    scenes = [make_scene(template) for _ in range(TRIALS)]

    for sigma in noise_levels:
        hits = {m: 0 for m in METHODS}
        for img, (x0, y0) in scenes:
            noisy = add_noise(img, sigma)
            for name, m in METHODS.items():
                x, y = locate(noisy, template, m)
                hits[name] += abs(x - x0) <= TOL and abs(y - y0) <= TOL
        for name in METHODS:
            noise_acc[name].append(hits[name] / TRIALS)

    for g in gains:
        hits = {m: 0 for m in METHODS}
        for img, (x0, y0) in scenes:
            lit = add_noise(lighting(img, g), 20)  # mild sensor noise on top
            for name, m in METHODS.items():
                x, y = locate(lit, template, m)
                hits[name] += abs(x - x0) <= TOL and abs(y - y0) <= TOL
        for name in METHODS:
            light_acc[name].append(hits[name] / TRIALS)

    for s in scales:
        h_single = h_multi = 0
        for img, (x0, y0) in scenes:
            # scale the whole scene; the true corner scales with it
            sc = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
            tx, ty = x0 * s, y0 * s
            t0 = time.perf_counter()
            x, y = locate(sc, template, cv2.TM_CCOEFF_NORMED)
            t_single.append(time.perf_counter() - t0)
            h_single += abs(x - tx) <= TOL and abs(y - ty) <= TOL
            t0 = time.perf_counter()
            (x, y), _ = multiscale_locate(sc, template)
            t_multi.append(time.perf_counter() - t0)
            h_multi += abs(x - tx) <= TOL and abs(y - ty) <= TOL
        scale_acc["CCOEFF single-scale"].append(h_single / TRIALS)
        scale_acc["CCOEFF multi-scale"].append(h_multi / TRIALS)

    # ---------------- report ----------------
    print(f"Trials per condition: {TRIALS}, hit tolerance {TOL}px")
    print("\nNoise sigma:", noise_levels)
    for n, a in noise_acc.items():
        print(f"  {n:15s}", " ".join(f"{v:.2f}" for v in a))
    print("\nLighting (+ noise sigma 20):", gains)
    for n, a in light_acc.items():
        print(f"  {n:15s}", " ".join(f"{v:.2f}" for v in a))
    print("\nScale:", scales)
    for n, a in scale_acc.items():
        print(f"  {n:20s}", " ".join(f"{v:.2f}" for v in a))
    print(f"\nMean time single-scale {1000*np.mean(t_single):.2f} ms, multi-scale {1000*np.mean(t_multi):.2f} ms")

    # ---------------- figure ----------------
    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 4)

    img, (x0, y0) = scenes[0]
    demo = add_noise(img, 60)
    res = cv2.matchTemplate(demo, template, cv2.TM_CCOEFF_NORMED)
    _, _, _, (x, y) = cv2.minMaxLoc(res)
    vis = cv2.cvtColor(demo, cv2.COLOR_GRAY2RGB)
    cv2.rectangle(vis, (x, y), (x + 40, y + 40), (255, 0, 0), 2)
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(template, cmap="gray", vmin=0, vmax=255); ax.set_title("Template (40×40)"); ax.axis("off")
    ax = fig.add_subplot(gs[0, 1:3]); ax.imshow(vis); ax.set_title("Scene, noise σ=60 — CCOEFF_NORMED match (red)"); ax.axis("off")
    ax = fig.add_subplot(gs[0, 3]); im = ax.imshow(res, cmap="magma"); ax.set_title("CCOEFF_NORMED response"); ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.035)

    ax = fig.add_subplot(gs[1, 0:2])
    for n, a in noise_acc.items():
        ax.plot(noise_levels, a, "o-", label=n)
    ax.set_xlabel("Gaussian noise σ"); ax.set_ylabel("hit rate"); ax.set_ylim(-0.05, 1.05)
    ax.set_title("Robustness to noise"); ax.legend(); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[1, 2])
    xs = np.arange(len(gains)); w = 0.27
    for i, (n, a) in enumerate(light_acc.items()):
        ax.bar(xs + (i - 1) * w, a, w, label=n.split("_")[0])
    ax.set_xticks(xs, [g.replace(" ", "\n", 1) for g in gains], fontsize=7)
    ax.set_ylim(0, 1.25); ax.set_title("Lighting change (+ noise σ=20)"); ax.legend(fontsize=8, ncol=3, loc="upper center")

    ax = fig.add_subplot(gs[1, 3])
    for n, a in scale_acc.items():
        ax.plot(scales, a, "o-", label=n)
    ax.set_xlabel("scene scale"); ax.set_ylim(-0.05, 1.05); ax.set_title("Scale change"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle("Day 011 — Template matching with OpenCV", fontsize=14)
    fig.tight_layout()
    fig.savefig("result.png", dpi=110)
    print("saved result.png")


if __name__ == "__main__":
    run()
