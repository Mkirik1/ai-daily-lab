# Day 002: Edge detection compared — Sobel vs Canny vs Laplacian

**Question:** which classic edge detector stays reliable as image noise grows?

**Data:** a generated 256×256 scene (rectangle, circle, triangle, ellipse) with exactly known edges, plus Gaussian noise σ = 0, 10, 25, 40.
All detectors use the same 5×5 Gaussian blur; Sobel and Laplacian are thresholded at 25% of their max response, Canny uses fixed thresholds 50/120.
Score: edge F1, where a pixel matches if a true edge lies within ±2 px.

| Detector | F1 σ=0 | F1 σ=10 | F1 σ=25 | F1 σ=40 | Time / image |
|---|---|---|---|---|---|
| **Sobel** | **1.000** | **1.000** | **0.994** | **0.962** | 0.32 ms |
| Canny | 1.000 | 1.000 | 0.886 | 0.198 | 0.20 ms |
| Laplacian | 0.861 | 0.860 | 0.832 | 0.587 | 0.07 ms |

![result](result.png)

**Takeaway:** Canny gives the cleanest one-pixel edges on clean images, but with fixed thresholds it collapses under heavy noise (precision 0.11 at σ=40), while relative-threshold Sobel barely degrades.
Caveat: Sobel's edges are ~3× thicker than the truth, which the ±2 px tolerance forgives; the Laplacian, as a second-derivative filter, is the most noise-sensitive by design.

Run: `python main.py`
