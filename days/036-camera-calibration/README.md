# Day 036: Camera calibration from synthetic chessboard views

**Question:** if we know the true camera, how closely does OpenCV's chessboard calibration recover its focal length, principal point and lens distortion, and how many views does it need?

**Data:** a virtual 640×480 camera (fx 620, fy 610, cx 322, cy 238, strong barrel distortion k1 = −0.28, k2 = 0.09, small tangential terms). A 9×6 chessboard (25 mm squares) is rendered from 20 random poses (350–650 mm away, tilted up to ~35°), warped through the lens model, then blurred and given noise and brightness changes. Corners come from `findChessboardCorners` + `cornerSubPix` (mean error 0.23 px vs the true projections).

| Lens model (20 views) | RMS reprojection | fx / fy | Focal error | Principal point error | Undistortion map error (mean) |
|---|---|---|---|---|---|
| Pinhole only | 1.133 px | 682.6 / 668.4 | 9.84% | 8.15 px | 34.11 px |
| **k1, k2, p1, p2** | **0.236 px** | 619.8 / 609.9 | **0.02%** | **0.77 px** | **0.86 px** |
| k1, k2, p1, p2, k3 | 0.236 px | 619.8 / 609.9 | 0.03% | 0.89 px | 1.08 px |

| Views (k1, k2, p1, p2) | 3 | 5 | 6 | 10 | 20 |
|---|---|---|---|---|---|
| Principal point error | 6.84 px | 3.54 px | 1.10 px | 1.56 px | 0.77 px |
| Undistortion map error | 7.95 px | 3.94 px | 1.26 px | 1.70 px | 0.86 px |

![result](result.png)

**Takeaway:** ignoring distortion is not a small loss: the fit still looks fine (1.1 px RMS) but the focal length is ~10% off and points near the edges are off by tens of pixels. With a 4-term lens model, 6+ views bring the principal point and undistortion to about 1 px. The extra k3 term reached the same RMS but generalised slightly worse, which is a mild sign of overfitting.

Run: `python main.py`
