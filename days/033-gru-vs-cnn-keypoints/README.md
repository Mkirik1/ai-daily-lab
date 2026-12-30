# Day 033: GRU vs 1D-CNN on keypoint-like sequences

**Question:** for classifying short gestures from a single tracked keypoint (x, y over time), does a recurrent model (GRU) beat a small temporal convolution net, and which one copes better when the gesture starts later in the clip than in training?

**Data:** synthetic wrist-like tracks, 48 frames × 2 coordinates, 6 gestures (circle CW / CCW, horizontal wave, vertical wave, diagonal swipe, figure-8) with random speed, phase, amplitude and length (24–32 frames), Gaussian jitter (σ = 0.35) and idle frames around the gesture; every track is mean-centred. 1,800 train / 600 test tracks with onset at frames 0–8, plus a 600-track *shifted* set with onset at frames 14–24. Both networks are written from scratch in NumPy (gradients checked numerically, max relative error < 1e-6), trained with Adam for 30 epochs, batch 32.

| Model | Params | Test accuracy | Shifted-onset accuracy | Train time |
|---|---|---|---|---|
| Logistic regression (flattened) | 582 | 0.182 | 0.170 | 0.0 s |
| GRU (32 units, last state) | 3,558 | **0.983** | 0.948 | 8.2 s |
| 1D-CNN (16→32 filters, k = 5, global avg pool) | 2,966 | 0.980 | **0.985** | 5.7 s |

![result](result.png)

**Takeaway:** both sequence models solve the task (~98%), while a flat linear model is at chance because phase and onset vary. The CNN with global pooling is shift-invariant by design and keeps 98.5% on late-onset gestures, whereas the GRU drops to 94.8% — with fewer parameters and faster training, the 1D-CNN is the better default for short keypoint gestures.

Run: `python main.py`
