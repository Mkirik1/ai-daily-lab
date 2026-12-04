# Day 007: Image augmentation gallery with OpenCV

**Question:** what do the classic OpenCV augmentations (flip, rotate, blur, noise, colour jitter) look like, and do they actually help a model trained on very little data?

**Data:** a generated colour scene for the gallery; scikit-learn `load_digits` (8×8) for the test, with only **150 training images** (15 per class), 5 random stratified splits.
The "shifted" test set is the same test images with a random rotation (±15°), a 3×3 blur and Gaussian noise (σ=20), i.e. slightly different capture conditions.
Augmented training = original 150 + 5 augmented copies each (rotate, random blur, brightness/contrast jitter, noise; no flip, since a mirrored 2 is not a 2). Same SVM (RBF, C=10) in both cases.

| Training set | Images | Clean test accuracy | Shifted test accuracy |
|---|---|---|---|
| Baseline | 150 | **0.947** ± 0.018 | 0.772 ± 0.030 |
| Augmented | 900 | 0.935 ± 0.016 | **0.884** ± 0.013 |

![result](result.png)

**Takeaway:** augmentation barely matters on clean data (−1.2 pts), but it makes the model far more robust when test images are rotated, blurred or noisy (+11.2 pts, with lower variance).
Pick augmentations that keep the label true: flips are fine for a house photo, wrong for digits.

Run: `python main.py`
