# Day 003: K-means colour quantisation

**Question:** how few colours does an image really need? K-means on RGB pixels picks the best k-colour palette; how fast does quality grow with k?

**Data:** a generated 256×256 RGB scene (gradient sky, sun, cloud, mountain, block, blur + noise), 56,147 unique colours.
Size is counted as palette + ⌈log2 k⌉-bit index per pixel, relative to raw 24-bit RGB.

| Colours k | PSNR | Size vs 24-bit | Fit time |
|---|---|---|---|
| 2 | 13.0 dB | 4.2% | 0.16 s |
| 4 | 16.2 dB | 8.3% | 0.03 s |
| 8 | 20.9 dB | 12.5% | 0.10 s |
| 16 | 25.0 dB | 16.7% | 0.10 s |
| **32** | **27.7 dB** | **20.9%** | 0.13 s |
| 64 | 30.2 dB | 25.1% | 0.20 s |

![result](result.png)

**Takeaway:** each doubling of k buys roughly 3–4 dB of PSNR for +4% of size; at 32 colours the image looks almost identical at about a fifth of the raw size.
Flat shapes are captured with very few colours — what eats the palette is the smooth gradient, which shows up as banding at small k.

Run: `python main.py`
