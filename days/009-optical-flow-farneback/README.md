# Day 009: Optical flow (Farneback) on a generated moving-shapes video

**Question:** how accurate is OpenCV's dense Farneback optical flow when we know the true motion, and how fast does it degrade with sensor noise?

**Data:** a generated 12-frame 320×240 video: three textured shapes moving at known constant speeds (1.5–3.2 px/frame) over a textured static background, plus Gaussian noise of increasing strength. Ground-truth flow is known for every pixel.

| Noise σ (grey levels) | Mean EPE, all pixels | Mean EPE, moving objects |
|---|---|---|
| 0 | 0.162 px | 0.072 px |
| 5 | 0.480 px | 0.191 px |
| 10 | 0.929 px | 0.352 px |
| 20 | 1.449 px | 0.677 px |
| 40 | 2.124 px | 1.231 px |

![result](result.png)

**Takeaway:** on clean frames Farneback is sub-pixel accurate inside moving objects (0.07 px); almost all error sits in a halo around object borders, where the smoothing window "bleeds" motion onto the static background.
Noise hurts the static background most (spurious motion), so all-pixel EPE grows ~13× from σ=0 to σ=40.

Run: `python main.py`
