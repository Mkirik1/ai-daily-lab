# Day 023: Perspective transform: "scan" a document photo

**Question:** how do you turn a tilted phone photo of a page into a flat scan, and which corner detector is accurate enough to make the result readable?

**Data:** generated scenes. A flat 420×594 "invoice" page (title, text lines, table) is warped by a random homography (corner jitter + in-plane rotation up to ±15°) onto an 800×640 striped desk with random round clutter, then gets uneven lighting and Gaussian noise.
3 difficulty levels × 30 photos. The true corners are known, so corner error and the similarity of the rectified page to the original (normalised cross-correlation, NCC) can be measured exactly.
A detection failure counts as NCC 0.

| Method | NCC mild (tilt 0.03, noise 6) | NCC medium (0.07, 12) | NCC strong (0.11, 20) | Median corner error | Good scans (< 3 px) | Detection failures |
|---|---|---|---|---|---|---|
| Naive crop of the true box (no warp) | 0.031 | -0.002 | -0.022 | – | – | – |
| Canny + 4-point contour | 0.483 | 0.511 | 0.358 | 1.23–1.43 px | 47–67 % | 33 / 90 |
| Otsu mask + 4-point hull | 0.670 | 0.626 | 0.574 | 2.65–3.03 px | 47–57 % | 7 / 90 |
| **Otsu mask + line-fit corner refine** | **0.818** | **0.801** | **0.740** | **0.53–0.55 px** | **87–90 %** | 7 / 90 |
| Oracle (true corners) | 0.946 | 0.929 | 0.891 | 0 | 100 % | – |

All detectors run in about 2–3 ms per photo on CPU.

![result](result.png)

**Takeaway:** without a perspective warp the page does not line up with the original at all (NCC ≈ 0), and Canny contours break on desk texture and clutter in a third of the photos.
Segmenting the bright page is far more reliable, and replacing the rough polygon corners with intersections of lines fitted to the four sides cuts the corner error from ~3 px to ~0.5 px, which brings the scan most of the way to the oracle.

Run: `python main.py`
