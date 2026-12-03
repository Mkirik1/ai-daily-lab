"""Day 006: Hough transform - finding lines and circles.

We draw a synthetic scene with KNOWN line segments and circles, add Gaussian
noise of growing strength, and check how many of the true shapes OpenCV's
probabilistic Hough lines (HoughLinesP) and Hough circles (HoughCircles)
recover, and how many false detections they produce.
"""
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SIZE = 400
# Ground truth: line segments (x1, y1, x2, y2) and circles (cx, cy, r)
LINES = [(20, 30, 380, 60), (40, 370, 200, 220), (360, 120, 300, 380), (30, 120, 30, 330)]
CIRCLES = [(110, 110, 35), (250, 180, 50), (300, 310, 30), (130, 300, 25), (330, 60, 22)]
NOISE_LEVELS = [0, 20, 40, 60, 80, 100, 120]


def make_scene(noise_sigma, rng):
    """Grey background, white outlines, plus additive Gaussian noise."""
    img = np.full((SIZE, SIZE), 60, np.uint8)
    for x1, y1, x2, y2 in LINES:
        cv2.line(img, (x1, y1), (x2, y2), 220, 2, cv2.LINE_AA)
    for cx, cy, r in CIRCLES:
        cv2.circle(img, (cx, cy), r, 220, 2, cv2.LINE_AA)
    noisy = img.astype(np.float32) + rng.normal(0, noise_sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def detect(img):
    """Denoise, then run both Hough detectors."""
    smooth = cv2.medianBlur(img, 5)
    smooth = cv2.GaussianBlur(smooth, (5, 5), 1.5)
    edges = cv2.Canny(smooth, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60,
                            minLineLength=60, maxLineGap=10)
    lines = [] if lines is None else [tuple(int(v) for v in l) for l in np.asarray(lines).reshape(-1, 4)]
    circles = cv2.HoughCircles(smooth, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
                               param1=150, param2=30, minRadius=15, maxRadius=70)
    circles = [] if circles is None else [tuple(float(v) for v in c) for c in np.asarray(circles).reshape(-1, 3)]
    return edges, lines, circles


def point_line_dist(px, py, line):
    x1, y1, x2, y2 = line
    return abs((x2 - x1) * (y1 - py) - (x1 - px) * (y2 - y1)) / np.hypot(x2 - x1, y2 - y1)


def angle(line):
    x1, y1, x2, y2 = line
    return np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180


def segment_matches(det, true, tol_px=4, tol_deg=3):
    """A detected segment matches a true line if it lies on it and is parallel."""
    d_ang = abs(angle(det) - angle(true))
    d_ang = min(d_ang, 180 - d_ang)
    on_line = all(point_line_dist(x, y, true) < tol_px for x, y in (det[:2], det[2:]))
    return d_ang < tol_deg and on_line


def score(lines, circles):
    """Recall of true shapes and number of false-positive detections."""
    line_hit = [any(segment_matches(d, t) for d in lines) for t in LINES]
    line_fp = sum(not any(segment_matches(d, t) for t in LINES) for d in lines)

    def circ_ok(d, t):
        return np.hypot(d[0] - t[0], d[1] - t[1]) < 5 and abs(d[2] - t[2]) < 5

    circ_hit = [any(circ_ok(d, t) for d in circles) for t in CIRCLES]
    circ_fp = sum(not any(circ_ok(d, t) for t in CIRCLES) for d in circles)
    return sum(line_hit), line_fp, sum(circ_hit), circ_fp


def main():
    rng = np.random.default_rng(6)
    rows, shown = [], {}
    for sigma in NOISE_LEVELS:
        img = make_scene(sigma, rng)
        t0 = time.perf_counter()
        edges, lines, circles = detect(img)
        ms = (time.perf_counter() - t0) * 1000
        lh, lfp, ch, cfp = score(lines, circles)
        rows.append((sigma, lh, lfp, ch, cfp, ms))
        if sigma in (0, 60, 120):
            shown[sigma] = (img, lines, circles)

    print(f"{'noise':>5} | lines found | line FP | circles found | circle FP | time ms")
    for s, lh, lfp, ch, cfp, ms in rows:
        print(f"{s:>5} | {lh}/{len(LINES):<9} | {lfp:>7} | {ch}/{len(CIRCLES):<11} | {cfp:>9} | {ms:7.1f}")

    # Figure: detections at three noise levels + recall curve
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
    for ax, (sigma, (img, lines, circles)) in zip(axes, shown.items()):
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        for x1, y1, x2, y2 in lines:
            cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)), (255, 60, 60), 2)
        for cx, cy, r in circles:
            cv2.circle(vis, (int(cx), int(cy)), int(r), (40, 200, 255), 2)
        ax.imshow(vis)
        ax.set_title(f"noise σ={sigma}: {len(lines)} segments, {len(circles)} circles")
        ax.axis("off")
    ax = axes[3]
    sig = [r[0] for r in rows]
    ax.plot(sig, [r[1] / len(LINES) for r in rows], "o-", label="line recall")
    ax.plot(sig, [r[3] / len(CIRCLES) for r in rows], "s-", label="circle recall")
    ax.set_ylabel("recall")
    ax.set_ylim(0, 1.05)
    ax2 = ax.twinx()  # false positives explode, so put them on a log axis
    ax2.plot(sig, [r[2] + 1 for r in rows], "^--", color="tab:red", label="line FP + 1")
    ax2.plot(sig, [r[4] + 1 for r in rows], "v--", color="tab:purple", label="circle FP + 1")
    ax2.set_yscale("log")
    ax2.set_ylabel("false positives + 1 (log)")
    ax.set_xlabel("Gaussian noise σ")
    ax.set_title("Recall and false positives vs noise")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("result.png", dpi=110)
    print("saved result.png")


if __name__ == "__main__":
    main()
