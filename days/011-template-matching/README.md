# Day 011: Template matching — find a pattern in an image

**Question:** which OpenCV `matchTemplate` method finds a low-contrast pattern most reliably under noise, lighting changes and scale changes?

**Data:** 60 generated 320×240 scenes (blurry background, 25 random shapes, 3 look-alike decoys) with a 40×40 ring-cross-square pattern pasted at a random spot. A hit = top-left corner within 4 px of the truth.

| Condition | SQDIFF_NORMED | CCORR_NORMED | CCOEFF_NORMED |
|---|---|---|---|
| Clean | 1.00 | 1.00 | 1.00 |
| Noise σ=60 | **0.98** | 0.65 | 0.72 |
| Noise σ=90 | **0.85** | 0.07 | 0.40 |
| Darker ×0.5 (+noise σ=20) | 0.00 | **1.00** | 0.85 |
| Offset +70 / gamma 2.0 | 0.00 / 0.00 | **1.00** / **1.00** | **1.00** / **1.00** |
| Left-to-right light gradient | 0.28 | 0.57 | **0.90** |

| Scale change (CCOEFF_NORMED) | ×0.7 | ×0.85 | ×1.0 | ×1.15 | ×1.3 | Time / scene |
|---|---|---|---|---|---|---|
| Single scale | 0.00 | 0.05 | 1.00 | 0.08 | 0.00 | 0.9 ms |
| Multi-scale (19 sizes, 0.6–1.5) | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | 16.4 ms |

![result](result.png)

**Takeaway:** SQDIFF_NORMED is the most noise-robust but collapses as soon as brightness changes; CCOEFF_NORMED (mean-subtracted) is the safe default because it keeps a ≥0.85 hit rate under every lighting change, including a gradient.
Plain template matching is not scale-invariant at all (±15% scale already drops hits to ≤8%), and a simple multi-scale loop fixes that for ~18× the compute.

Run: `python main.py`
