# Day 016: Image denoising compared

**Question:** which classic denoiser — Gaussian blur, median, bilateral or non-local means — restores an image best, and does the answer depend on the type of noise?

**Data:** a generated 256×256 grayscale scene (smooth gradient background, flat shapes, sharp edges, text and fine stripes), corrupted with (a) additive Gaussian noise σ = 25 and (b) 10% salt-and-pepper noise. All filters are OpenCV with fixed, typical parameters (Gaussian 5×5 σ 1.2, median 5×5, bilateral d = 9 / σ 75 / 75, NLM h = 25, 7×7 patches, 21×21 search). Quality is PSNR and SSIM against the clean image; time is the mean of 5 runs on the Gaussian-noise input.

| Method | Gaussian noise: PSNR | Gaussian noise: SSIM | Salt & pepper: PSNR | Salt & pepper: SSIM | Time, ms |
|---|---|---|---|---|---|
| Noisy input | 20.52 | 0.292 | 15.02 | 0.206 | — |
| Gaussian 5×5 | 25.31 | 0.745 | 22.83 | 0.553 | 0.1 |
| Median 5×5 | 27.09 | 0.768 | **29.00** | **0.973** | 0.2 |
| Bilateral | 28.29 | 0.857 | 18.80 | 0.391 | 1.3 |
| Non-local means | **32.19** | **0.955** | 17.74 | 0.380 | 52.3 |

![result](result.png)

**Takeaway:** there is no single best denoiser — match the filter to the noise. Non-local means wins clearly on Gaussian noise (+11.7 dB) but is over 100× slower than a blur, while on impulse noise it and the bilateral filter fail and a cheap median filter is almost perfect (SSIM 0.97).

Run: `python main.py`
