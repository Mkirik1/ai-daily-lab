# Day 014: Contours and shape classification

**Question:** can a textbook contour rule (count polygon corners + circularity) tell circles, squares and triangles apart, and does a small learned model on the same contours do better when images get noisy?

**Data:** synthetic 128×128 images drawn with OpenCV: one filled circle, square or triangle per image, random position, size (radius 8–34 px) and rotation, plus Gaussian pixel noise. Contours come from blur → Otsu threshold → opening → `findContours`. The random forest (200 trees) is trained on 1,800 shapes at noise std 0/60/120 and tested on 900 fresh shapes per noise level.

| Pixel noise std | Rule (approxPolyDP + circularity) | Random forest (contour features) |
|---|---|---|
| 0 | 0.947 | **1.000** |
| 40 | 0.949 | **1.000** |
| 80 | 0.952 | **1.000** |
| 120 | 0.897 | **0.968** |
| 160 | 0.756 | **0.893** |
| 200 | 0.654 | **0.818** |

On clean images the rule is perfect for circles (1.000) and squares (0.983) but gets only 0.880 of triangles: small triangles have rounded pixel corners and their approximated polygon gains extra vertices.

![result](result.png)

**Takeaway:** the corner-count rule is a fine first try, but it is brittle on small or noisy shapes; feeding the same contour (circularity, solidity, extent, vertex count, Hu moments) into a tiny random forest fixes the clean case completely and keeps 0.82 accuracy where the rule falls to 0.65.

Run: `python main.py`
