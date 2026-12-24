"""Day 027: Histogram equalisation and CLAHE on low-light images.

A clean grayscale "scene" (gradients, shapes, fine texture, text) is generated
with OpenCV, then turned into a low-light photo: uneven illumination
(vignette + light falling off to one side), exposure squeezed into the bottom
~15 % of the range, sensor noise and 8-bit quantisation.

Enhancement methods compared:
  - gamma correction + stretch (global, monotone curve)
  - global histogram equalisation (cv2.equalizeHist)
  - CLAHE with several clip limits (cv2.createCLAHE, 8x8 tiles)
  - gamma + stretch followed by CLAHE, with and without a bilateral denoise

Metrics against the clean scene:
  - SSIM (structure; computed here with OpenCV, no extra packages)
  - edge F1: Canny edges of the enhanced image vs Canny edges of the clean one
  - noise std in a flat patch (how much the method amplifies noise)
Results are averaged over several noise / darkness seeds.
"""
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H, W = 384, 512
SEEDS = range(5)


def make_scene():
    """Clean 8-bit test scene: background bands, shapes, texture, text."""
    img = np.zeros((H, W), np.uint8)
    img[:] = 110                                      # flat mid-grey background
    img[:, :W // 4] = 70                              # four vertical bands of grey
    img[:, W // 4:W // 2] = 150
    img[:, 3 * W // 4:] = 190
    cv2.rectangle(img, (30, 40), (150, 140), 230, -1)
    cv2.circle(img, (300, 110), 60, 40, -1)
    cv2.circle(img, (300, 110), 30, 200, -1)
    pts = np.array([[400, 50], [480, 160], [360, 170]], np.int32)
    cv2.fillPoly(img, [pts], 90)
    # fine checker texture (low contrast: hard to see after darkening)
    yy, xx = np.mgrid[0:110, 0:170]
    img[230:340, 30:200] = 120 + 25 * (((yy // 6) + (xx // 6)) % 2)
    # thin lines of decreasing contrast
    for i, c in enumerate([60, 40, 25, 15]):
        cv2.line(img, (240, 220 + 30 * i), (470, 220 + 30 * i), 110 + c, 2)
    cv2.putText(img, "LOW LIGHT 027", (250, 370), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, 210, 2, cv2.LINE_AA)
    return img


def darken(clean, seed):
    """Simulate a dark, unevenly lit, noisy 8-bit capture."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    vignette = 1.0 - 0.45 * r2
    side = 1.0 - 0.55 * (xx / W)                       # light comes from the left
    exposure = rng.uniform(0.12, 0.18)                 # how dark the shot is
    signal = clean.astype(np.float32) * vignette * side * exposure
    noisy = signal + rng.normal(0, 1.6, signal.shape)  # read noise (in DN)
    noisy += rng.normal(0, 1, signal.shape) * np.sqrt(np.maximum(signal, 0)) * 0.35
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def ssim(a, b):
    """Standard SSIM (Wang et al. 2004) with an 11x11 Gaussian window."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_a, mu_b = blur(a), blur(b)
    s_aa = blur(a * a) - mu_a ** 2
    s_bb = blur(b * b) - mu_b ** 2
    s_ab = blur(a * b) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / \
        ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return float(m[5:-5, 5:-5].mean())


def edge_f1(img, ref_edges, tol=2):
    """F1 of Canny edges with a `tol`-pixel matching tolerance."""
    # stretch 1-99 % first so overall brightness alone does not decide whether
    # Canny's fixed thresholds fire; what is left is local contrast vs noise
    x = img.astype(np.float32)
    lo, hi = np.percentile(x, [1, 99])
    x = (np.clip((x - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
    blur = cv2.GaussianBlur(x, (5, 5), 1.2)
    e = cv2.Canny(blur, 50, 120) > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    ref_d = cv2.dilate(ref_edges.astype(np.uint8), k) > 0
    e_d = cv2.dilate(e.astype(np.uint8), k) > 0
    if e.sum() == 0:
        return 0.0
    precision = (e & ref_d).sum() / e.sum()
    recall = (ref_edges & e_d).sum() / ref_edges.sum()
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def gamma_stretch(img, gamma=0.5):
    x = img.astype(np.float32)
    lo, hi = np.percentile(x, [0.5, 99.5])
    x = np.clip((x - lo) / (hi - lo + 1e-6), 0, 1) ** gamma
    return (x * 255).astype(np.uint8)


def clahe(img, clip):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(img)


METHODS = {
    "dark input": lambda x: x,
    "gamma 0.5 + stretch": gamma_stretch,
    "global HE": cv2.equalizeHist,
    "CLAHE clip 1.5": lambda x: clahe(x, 1.5),
    "CLAHE clip 3": lambda x: clahe(x, 3.0),
    "CLAHE clip 8": lambda x: clahe(x, 8.0),
    "gamma + CLAHE 2": lambda x: clahe(gamma_stretch(x), 2.0),
    "denoise + gamma + CLAHE 2": lambda x: clahe(gamma_stretch(cv2.bilateralFilter(x, 7, 6, 5)), 2.0),
}

clean = make_scene()
ref_edges = cv2.Canny(cv2.GaussianBlur(clean, (5, 5), 1.2), 50, 120) > 0
FLAT = (slice(180, 215), slice(400, 500))   # flat background patch (right side, dark)

results = {name: [] for name in METHODS}
examples = {}
for seed in SEEDS:
    dark = darken(clean, seed)
    for name, fn in METHODS.items():
        out = fn(dark)
        results[name].append([
            ssim(out, clean),
            edge_f1(out, ref_edges),
            out[FLAT].astype(np.float32).std(),
            out.mean(),
        ])
        if seed == 0:
            examples[name] = out

print(f"{'method':26s} {'SSIM':>6s} {'edgeF1':>7s} {'noise':>6s} {'mean':>6s}")
summary = {}
for name, rows in results.items():
    r = np.array(rows).mean(axis=0)
    summary[name] = r
    print(f"{name:26s} {r[0]:6.3f} {r[1]:7.3f} {r[2]:6.1f} {r[3]:6.1f}")
print(f"clean reference      noise {clean[FLAT].std():.1f}, mean {clean.mean():.1f}")

# ---- clip-limit sweep: the trade-off between edges recovered and noise amplified
clips = [0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16]
sweep = []
for c in clips:
    vals = []
    for seed in SEEDS:
        out = clahe(darken(clean, seed), c)
        vals.append([ssim(out, clean), edge_f1(out, ref_edges), out[FLAT].astype(np.float32).std()])
    sweep.append(np.mean(vals, axis=0))
sweep = np.array(sweep)
best = clips[int(np.argmax(sweep[:, 1]))]
print("clip sweep (clip, SSIM, edgeF1, noise):")
for c, s in zip(clips, sweep):
    print(f"  {c:5.1f} {s[0]:.3f} {s[1]:.3f} {s[2]:5.1f}")
print(f"best edge F1 at clip {best}")

# ---- figure
show = ["dark input", "gamma 0.5 + stretch", "global HE", "CLAHE clip 3",
        "gamma + CLAHE 2", "denoise + gamma + CLAHE 2"]
fig = plt.figure(figsize=(16, 9.5))
gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.9])
ax = fig.add_subplot(gs[0, 0])
ax.imshow(clean, cmap="gray", vmin=0, vmax=255)
ax.set_title("clean scene (ground truth)")
ax.axis("off")
for i, name in enumerate(show):
    ax = fig.add_subplot(gs[(i + 1) // 4, (i + 1) % 4])
    ax.imshow(examples[name], cmap="gray", vmin=0, vmax=255)
    s = summary[name]
    ax.set_title(f"{name}\nSSIM {s[0]:.2f} | edge F1 {s[1]:.2f} | noise {s[2]:.1f}", fontsize=9)
    ax.axis("off")
ax = fig.add_subplot(gs[1, 3])
for name, col in [("dark input", "k"), ("global HE", "C1"), ("CLAHE clip 3", "C2")]:
    ax.hist(examples[name].ravel(), bins=64, range=(0, 255), histtype="step",
            color=col, label=name, density=True)
ax.hist(clean.ravel(), bins=64, range=(0, 255), color="0.7", alpha=0.5,
        label="clean", density=True)
ax.set_yscale("log")
ax.set_title("intensity histograms")
ax.legend(fontsize=8)
ax = fig.add_subplot(gs[2, :2])
ax.plot(clips, sweep[:, 1], "o-", label="edge F1")
ax.plot(clips, sweep[:, 0], "s-", label="SSIM")
ax.set_xscale("log")
ax.set_xlabel("CLAHE clip limit")
ax.set_ylabel("score")
ax2 = ax.twinx()
ax2.plot(clips, sweep[:, 2], "^--", color="C3", label="noise std (flat patch)")
ax2.set_ylabel("noise std", color="C3")
ax.legend(loc="center left")
ax2.legend(loc="upper center")
ax.set_title("CLAHE on the raw dark image: higher clip = more noise, fewer true edges")
ax = fig.add_subplot(gs[2, 2:])
names = list(METHODS)
x = np.arange(len(names))
ax.bar(x - 0.2, [summary[n][1] for n in names], 0.4, label="edge F1")
ax.bar(x + 0.2, [summary[n][0] for n in names], 0.4, label="SSIM")
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
ax.legend()
ax.set_title(f"mean over {len(SEEDS)} noisy dark captures")
fig.tight_layout()
fig.savefig("result.png", dpi=110)
print("saved result.png")
