# Day 034: Image hashing for near-duplicate detection

**Question:** which 64-bit perceptual hash (aHash, dHash, pHash) best tells edited copies of an image apart from different images?

**Data:** 200 generated scenes (OpenCV gradients + random shapes, 256×256). Each scene gets 5 edits: JPEG q=25, downscale to 96 px and back, brightness/contrast, blur + noise, 6% crop. Positives = original vs its edit (1,000 pairs); negatives = original vs an edit of another scene (~3,000 pairs). Hashes are written from scratch with NumPy/OpenCV.

| Hash | ROC AUC | Threshold (FPR ≤ 1%) | Recall | Mean dist. dup / different | ms per image |
|---|---|---|---|---|---|
| aHash | 0.999 | ≤ 8 bits | 0.967 | 1.5 / 31.7 | 0.06 |
| dHash | 0.999 | ≤ 12 bits | 0.990 | 2.5 / 30.1 | 0.12 |
| **pHash** | **1.000** | ≤ 19 bits | **0.995** | 2.8 / 31.5 | 0.07 |

Recall per edit at that threshold:

| Hash | JPEG | Resize | Brightness | Blur + noise | Crop 6% |
|---|---|---|---|---|---|
| aHash | 1.000 | 1.000 | 0.970 | 0.995 | 0.870 |
| dHash | 0.995 | 1.000 | 0.990 | 0.990 | 0.975 |
| pHash | 1.000 | 1.000 | 1.000 | 1.000 | 0.975 |

![result](result.png)

**Takeaway:** compression, resizing and noise barely move any hash; the hard case is cropping, where aHash drops to 87% recall while dHash and pHash keep 97.5%.
pHash separates duplicates from different images best (its "different" distances cluster tightly around 32 bits), at about the same speed as aHash.

Run: `python main.py`
