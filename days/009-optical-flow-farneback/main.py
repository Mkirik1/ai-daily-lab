"""Day 009: Dense optical flow (Farneback) on a generated moving-shapes video.

We render a small synthetic video: three textured shapes moving with known,
constant velocities over a textured static background. Because we generated
the motion, we know the true flow of every pixel, so we can measure how
accurate OpenCV's Farneback optical flow is (endpoint error, EPE) and how it
degrades as sensor noise grows.
"""
import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np

SEED = 0
H, W = 240, 320
N_FRAMES = 12

# (shape, centre x, centre y, size, vx, vy) - velocities in pixels / frame
OBJECTS = [
    ("rect", 70, 70, 30, 3.0, 1.0),
    ("circle", 230, 80, 28, -2.0, 2.0),
    ("rect", 160, 180, 24, 1.5, -2.5),
]


def textured(rng, h, w, scale):
    """Smooth random texture so the flow algorithm has gradients to track."""
    noise = rng.random((h, w)).astype(np.float32)
    return cv2.GaussianBlur(noise, (0, 0), scale)


def render(t, bg, tex, rng_noise=None, sigma=0.0):
    """Render frame t and its ground-truth flow from frame t to t+1."""
    img = bg.copy()
    flow = np.zeros((H, W, 2), np.float32)
    for k, (kind, cx, cy, s, vx, vy) in enumerate(OBJECTS):
        x, y = cx + vx * t, cy + vy * t
        mask = np.zeros((H, W), np.uint8)
        if kind == "rect":
            cv2.rectangle(mask, (int(round(x - s)), int(round(y - s))),
                          (int(round(x + s)), int(round(y + s))), 255, -1)
        else:
            cv2.circle(mask, (int(round(x)), int(round(y))), s, 255, -1)
        # Texture moves together with the object (shifted copy of tex[k]).
        M = np.float32([[1, 0, vx * t], [0, 1, vy * t]])
        moved = cv2.warpAffine(tex[k], M, (W, H), borderMode=cv2.BORDER_REFLECT)
        m = mask > 0
        img[m] = moved[m]
        flow[m] = (vx, vy)
    img8 = np.clip(img * 255, 0, 255)
    if sigma > 0:
        img8 = np.clip(img8 + rng_noise.normal(0, sigma, img8.shape), 0, 255)
    return img8.astype(np.uint8), flow


def farneback(a, b):
    return cv2.calcOpticalFlowFarneback(a, b, None, pyr_scale=0.5, levels=3,
                                        winsize=15, iterations=3, poly_n=5,
                                        poly_sigma=1.2, flags=0)


def epe(pred, gt, mask=None):
    err = np.linalg.norm(pred - gt, axis=2)
    return float(err[mask].mean() if mask is not None else err.mean())


def run(sigma, bg, tex):
    """Mean EPE over all consecutive frame pairs at a given noise level."""
    rng_noise = np.random.default_rng(SEED + 1)
    frames, gts = zip(*[render(t, bg, tex, rng_noise, sigma) for t in range(N_FRAMES)])
    all_e, mov_e, last = [], [], None
    for t in range(N_FRAMES - 1):
        pred = farneback(frames[t], frames[t + 1])
        gt = gts[t]
        moving = np.linalg.norm(gt, axis=2) > 0
        all_e.append(epe(pred, gt))
        mov_e.append(epe(pred, gt, moving))
        last = (frames[t], pred, gt)
    return np.mean(all_e), np.mean(mov_e), last


def flow_to_bgr(flow, max_mag=4.0):
    """Classic HSV visualisation: hue = direction, brightness = speed."""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((H, W, 3), np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / max_mag * 255, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def main():
    rng = np.random.default_rng(SEED)
    bg = textured(rng, H, W, 3) * 0.6 + 0.2
    tex = [textured(rng, H, W, 2) for _ in OBJECTS]

    sigmas = [0, 5, 10, 20, 40]
    rows = []
    for s in sigmas:
        e_all, e_mov, last = run(s, bg, tex)
        rows.append((s, e_all, e_mov))
        print(f"noise sigma={s:>2}: EPE all={e_all:.3f} px, moving={e_mov:.3f} px")
        if s == 0:
            clean = last

    frame, pred, gt = clean
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    ax[0, 0].imshow(frame, cmap="gray")
    ax[0, 0].set_title("frame (clean)")
    ax[0, 1].imshow(flow_to_bgr(gt))
    ax[0, 1].set_title("ground-truth flow")
    ax[0, 2].imshow(flow_to_bgr(pred))
    ax[0, 2].set_title("Farneback flow")
    err = np.linalg.norm(pred - gt, axis=2)
    im = ax[1, 0].imshow(err, cmap="magma", vmin=0, vmax=3)
    ax[1, 0].set_title("endpoint error (px)")
    fig.colorbar(im, ax=ax[1, 0], fraction=0.035)
    step = 12
    ys, xs = np.mgrid[step // 2:H:step, step // 2:W:step]
    ax[1, 1].imshow(frame, cmap="gray")
    ax[1, 1].quiver(xs, ys, pred[ys, xs, 0], -pred[ys, xs, 1], color="lime",
                    angles="xy", scale_units="xy", scale=0.25)
    ax[1, 1].set_title("Farneback vectors (x4)")
    for a in ax.flat[:5]:
        a.axis("off")
    s_arr = [r[0] for r in rows]
    ax[1, 2].plot(s_arr, [r[1] for r in rows], "o-", label="all pixels")
    ax[1, 2].plot(s_arr, [r[2] for r in rows], "s-", label="moving objects")
    ax[1, 2].set_xlabel("Gaussian noise sigma (grey levels)")
    ax[1, 2].set_ylabel("mean EPE (px)")
    ax[1, 2].set_title("accuracy vs sensor noise")
    ax[1, 2].grid(alpha=0.3)
    ax[1, 2].legend()
    fig.suptitle("Day 009: Farneback optical flow on synthetic moving shapes")
    fig.tight_layout()
    fig.savefig("result.png", dpi=110)
    print("saved result.png")


if __name__ == "__main__":
    main()
