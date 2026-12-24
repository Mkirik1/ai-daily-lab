# Day 027: Histogram equalisation and CLAHE on low-light images

**Question:** on a dark, noisy, unevenly lit image, does global histogram equalisation or CLAHE recover the scene better, and what does the clip limit trade off?

**Data:** an OpenCV-generated 512×384 test scene (grey bands, shapes, a low-contrast checker, thin lines, text), turned into 5 low-light captures: vignette + light falling off to the right, exposure 12–18 %, read + shot noise, 8-bit quantisation. Metrics vs the clean scene, averaged over the 5 captures: SSIM, Canny edge F1 (2 px tolerance, after a 1–99 % stretch so brightness alone doesn't decide), and noise std in a flat patch.

| Method | SSIM | Edge F1 | Noise std | Mean level |
|---|---|---|---|---|
| Dark input | 0.120 | 0.631 | 2.7 | 10.1 |
| Gamma 0.5 + stretch | 0.265 | 0.684 | 21.5 | 152.5 |
| Global HE | 0.193 | 0.312 | 42.1 | 133.7 |
| CLAHE clip 1.5 | 0.220 | 0.441 | 5.9 | 21.6 |
| CLAHE clip 3 | 0.244 | 0.333 | 9.1 | 30.6 |
| CLAHE clip 8 | 0.213 | 0.214 | 19.5 | 56.0 |
| Gamma + CLAHE 2 | 0.239 | 0.579 | 22.8 | 151.8 |
| **Bilateral denoise + gamma + CLAHE 2** | **0.656** | **0.819** | 17.6 | 145.5 |

Clip-limit sweep (CLAHE on the raw dark image): edge F1 falls steadily from 0.548 at clip 0.5 to 0.175 at clip 16 while flat-patch noise grows from 3.8 to 34.4; SSIM peaks at only 0.245 around clip 3–4.

![result](result.png)

**Takeaway:** in low light the problem is noise, not the histogram: global HE amplifies it 15× (noise std 42) and halves edge F1, and every step up in CLAHE clip limit trades true edges for noise.
Denoising *before* the contrast step is what matters — bilateral + gamma + CLAHE lifts SSIM from 0.24 to 0.66 and edge F1 to 0.82, far ahead of any equaliser on its own.

Run: `python main.py`
