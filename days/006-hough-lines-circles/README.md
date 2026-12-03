# Day 006: Hough transform: finding lines and circles

**Question:** how much noise can OpenCV's Hough detectors take before they stop finding the right shapes and start hallucinating new ones?

**Data:** a generated 400×400 scene with 4 known line segments and 5 known circles, plus Gaussian noise σ = 0…120.
Pipeline: median + Gaussian blur → Canny → `HoughLinesP` for lines, `HoughCircles` (gradient method) for circles.
A line counts as found if a detected segment lies on it (both ends within 4 px, angle within 3°); a circle if centre and radius are within 5 px.

| Noise σ | Lines found | Line false positives | Circles found | Circle false positives | Time |
|---|---|---|---|---|---|
| 0 | 4/4 | 0 | 5/5 | 0 | 5 ms |
| 40 | 4/4 | 0 | 5/5 | 0 | 4 ms |
| 60 | 4/4 | 0 | 5/5 | 0 | 8 ms |
| 80 | 4/4 | 4 | 5/5 | 1 | 14 ms |
| 100 | 4/4 | 111 | 4/5 | 67 | 94 ms |
| **120** | 4/4 | **260** | **1/5** | **104** | 335 ms |

![result](result.png)

**Takeaway:** with fixed thresholds both detectors are perfect up to σ=60, then fail by flooding the image with false detections rather than by missing shapes;
the "4/4 lines" at σ=120 is meaningless because 260 random segments cover everything. Precision, not recall, is the metric to watch, and thresholds must be tuned to the noise level.

Run: `python main.py`
