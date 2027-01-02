"""Day 036: camera calibration from synthetic chessboard views.

We invent a camera with known intrinsics (focal lengths, principal point) and
lens distortion, render chessboard photos from random poses through it, then
let OpenCV find the corners and recover the camera. Because the ground truth is
known, we can measure how close calibration gets and how many views it needs.
"""
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(36)

# ---------------------------------------------------------------- true camera
W, H = 640, 480
K_TRUE = np.array([[620.0, 0, 322.0], [0, 610.0, 238.0], [0, 0, 1]])
DIST_TRUE = np.array([-0.28, 0.09, 0.0010, -0.0006, 0.0])  # k1 k2 p1 p2 k3

# ---------------------------------------------------------------- chessboard
COLS, ROWS = 9, 6          # inner corners
SQUARE = 25.0              # mm
PX_PER_MM = 8              # texture resolution
MARGIN = 1                 # extra white square around the board

# board texture: (COLS+1) x (ROWS+1) squares plus a white border
tex_w = (COLS + 1 + 2 * MARGIN) * SQUARE * PX_PER_MM
tex_h = (ROWS + 1 + 2 * MARGIN) * SQUARE * PX_PER_MM
texture = np.full((int(tex_h), int(tex_w)), 255, np.uint8)
s = int(SQUARE * PX_PER_MM)
for r in range(ROWS + 1):
    for c in range(COLS + 1):
        if (r + c) % 2 == 0:
            y0, x0 = (r + MARGIN) * s, (c + MARGIN) * s
            texture[y0:y0 + s, x0:x0 + s] = 0

# 3D inner-corner coordinates on the board plane (z = 0), in mm
obj = np.zeros((ROWS * COLS, 3), np.float32)
obj[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * SQUARE
# first inner corner sits at texture pixel ((MARGIN+1)*s, (MARGIN+1)*s)
ORIGIN_MM = (MARGIN + 1) * SQUARE


def random_pose():
    """Board tilted by up to ~35 deg, 350-650 mm in front of the camera."""
    rvec = rng.uniform(-0.6, 0.6, 3) * np.array([1, 1, 0.5])
    R, _ = cv2.Rodrigues(rvec)
    z = rng.uniform(350, 650)
    centre = np.array([COLS - 1, ROWS - 1, 0]) * SQUARE / 2
    # aim the board centre roughly at the image centre, with some offset
    offset = np.array([rng.uniform(-0.25, 0.25) * z, rng.uniform(-0.2, 0.2) * z, z])
    tvec = offset - R @ centre
    return rvec, tvec


# pixel grid of the distorted output image, converted once to ideal
# (undistorted) pinhole pixel positions: used to "bend" every render
grid = np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1).reshape(-1, 1, 2).astype(np.float64)
ideal = cv2.undistortPoints(grid, K_TRUE, DIST_TRUE, P=K_TRUE,
                            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-6))
MAP_X = ideal[:, 0, 0].reshape(H, W).astype(np.float32)
MAP_Y = ideal[:, 0, 1].reshape(H, W).astype(np.float32)


def render(rvec, tvec):
    """Photo of the board: pinhole projection, then lens distortion, blur, noise."""
    R, _ = cv2.Rodrigues(rvec)
    # homography board-mm -> ideal pixels, then texture-px -> board-mm
    Hb = K_TRUE @ np.column_stack([R[:, 0], R[:, 1], tvec])
    T = np.array([[1 / PX_PER_MM, 0, -ORIGIN_MM], [0, 1 / PX_PER_MM, -ORIGIN_MM], [0, 0, 1]])
    pinhole = cv2.warpPerspective(texture, Hb @ T, (W, H), flags=cv2.INTER_AREA,
                                  borderValue=150)
    img = cv2.remap(pinhole, MAP_X, MAP_Y, cv2.INTER_LINEAR, borderValue=150)
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    img = img.astype(np.float32) * rng.uniform(0.6, 1.0) + rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- capture views
N_VIEWS = 20
images, img_points, obj_points, true_poses = [], [], [], []
t0 = time.time()
attempts = 0
while len(images) < N_VIEWS and attempts < 200:
    attempts += 1
    rvec, tvec = random_pose()
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K_TRUE, DIST_TRUE)
    p = proj.reshape(-1, 2)
    if p.min() < 25 or p[:, 0].max() > W - 25 or p[:, 1].max() > H - 25:
        continue  # board partly outside the frame: skip this pose
    img = render(rvec, tvec)
    ok, corners = cv2.findChessboardCorners(img, (COLS, ROWS))
    if not ok:
        continue
    corners = cv2.cornerSubPix(img, corners, (5, 5), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3))
    # make sure the detected order matches our object points
    if np.linalg.norm(corners[0, 0] - p[0]) > np.linalg.norm(corners[-1, 0] - p[0]):
        corners = corners[::-1].copy()
    images.append(img)
    img_points.append(corners)
    obj_points.append(obj)
    true_poses.append((rvec, tvec, p))
print(f"captured {len(images)} usable views from {attempts} poses in {time.time() - t0:.1f} s")

det_err = np.concatenate([np.linalg.norm(ip.reshape(-1, 2) - tp[2], axis=1)
                          for ip, tp in zip(img_points, true_poses)])
print(f"corner detection error vs true projection: mean {det_err.mean():.3f} px, "
      f"max {det_err.max():.3f} px")


def calibrate(n, flags=0):
    rms, K, dist, rv, tv = cv2.calibrateCamera(obj_points[:n], img_points[:n], (W, H),
                                               None, None, flags=flags)
    return rms, K, dist.ravel()


def param_errors(K, dist):
    e_f = np.mean([abs(K[0, 0] - K_TRUE[0, 0]) / K_TRUE[0, 0],
                   abs(K[1, 1] - K_TRUE[1, 1]) / K_TRUE[1, 1]]) * 100
    e_c = np.hypot(K[0, 2] - K_TRUE[0, 2], K[1, 2] - K_TRUE[1, 2])
    # mean displacement error of the undistortion map over the whole frame
    pts = np.stack(np.meshgrid(np.linspace(0, W, 33), np.linspace(0, H, 25)), -1)
    pts = pts.reshape(-1, 1, 2).astype(np.float64)
    u_true = cv2.undistortPoints(pts, K_TRUE, DIST_TRUE, P=K_TRUE)
    u_est = cv2.undistortPoints(pts, K, dist, P=K_TRUE)
    e_map = np.linalg.norm(u_true - u_est, axis=2).mean()
    return e_f, e_c, e_map


# ---------------------------------------------------------------- experiments
NO_DIST = (cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
rows = []
MODELS = [("pinhole only", NO_DIST),
          ("k1,k2,p1,p2", cv2.CALIB_FIX_K3),
          ("k1,k2,p1,p2,k3", 0)]
for name, flags in MODELS:
    rms, K, dist = calibrate(len(images), flags)
    e_f, e_c, e_map = param_errors(K, dist)
    rows.append((name, rms, K, dist, e_f, e_c, e_map))
    print(f"{name:16s} RMS {rms:.3f} px | fx {K[0,0]:.1f} fy {K[1,1]:.1f} "
          f"cx {K[0,2]:.1f} cy {K[1,2]:.1f} | k1 {dist[0]:+.3f} k2 {dist[1]:+.3f} | "
          f"focal err {e_f:.2f}% | pp err {e_c:.2f} px | undistort err {e_map:.2f} px")

views = [3, 4, 5, 6, 8, 10, 12, 15, 20]
views = [v for v in views if v <= len(images)]
curve = []
for n in views:
    rms, K, dist = calibrate(n, cv2.CALIB_FIX_K3)
    curve.append((n, rms) + param_errors(K, dist))
    print(f"views {n:2d}: RMS {rms:.3f} px, focal err {curve[-1][2]:.2f}%, "
          f"pp err {curve[-1][3]:.2f} px, undistort err {curve[-1][4]:.2f} px")
curve = np.array(curve)

# ---------------------------------------------------------------- figure
_, K_best, dist_best = calibrate(len(images), cv2.CALIB_FIX_K3)
sample = images[int(np.argmax([np.abs(tp[0]).sum() for tp in true_poses]))]
sample_idx = [i for i, im in enumerate(images) if im is sample][0]
vis = cv2.cvtColor(sample, cv2.COLOR_GRAY2BGR)
cv2.drawChessboardCorners(vis, (COLS, ROWS), img_points[sample_idx], True)
newK, _ = cv2.getOptimalNewCameraMatrix(K_best, dist_best, (W, H), 0)
undist = cv2.undistort(sample, K_best, dist_best, None, newK)

fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
ax[0, 0].imshow(vis[..., ::-1])
ax[0, 0].set_title("Synthetic photo (barrel distortion) + detected corners")
ax[0, 1].imshow(undist, cmap="gray")
ax[0, 1].set_title("Undistorted with the estimated model")
for a in ax[0]:
    a.axis("off")

a = ax[1, 0]
a.plot(curve[:, 0], curve[:, 2], "o-", label="focal length error, %")
a.plot(curve[:, 0], curve[:, 3], "s-", label="principal point error, px")
a.plot(curve[:, 0], curve[:, 4], "^-", label="undistortion map error (mean), px")
a.set_yscale("log")
a.set_xlabel("number of chessboard views")
a.set_title("Accuracy vs number of views (k1,k2,p1,p2 model)")
a.grid(alpha=0.3, which="both")
a.legend()

a = ax[1, 1]
x = np.arange(len(rows))
a.bar(x - 0.2, [r[1] for r in rows], 0.4, color="#4c72b0", label="RMS reprojection error, px")
a.bar(x + 0.2, [r[6] for r in rows], 0.4, color="#dd8452", label="undistortion map error, px")
for i, r in enumerate(rows):
    a.text(i - 0.2, r[1], f"{r[1]:.2f}", ha="center", va="bottom", fontsize=9)
    a.text(i + 0.2, r[6], f"{r[6]:.2f}", ha="center", va="bottom", fontsize=9)
a.set_xticks(x, [r[0] for r in rows])
a.set_yscale("log")
a.legend()
a.set_title(f"Lens model matters ({len(images)} views)")
fig.suptitle("Day 036 - camera calibration on synthetic chessboards", fontsize=14)
fig.tight_layout()
fig.savefig("result.png", dpi=110)
print("saved result.png")
