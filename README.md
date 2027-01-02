# AI Daily Lab

One small, working AI / ML / computer vision experiment every day: code, a result image and a short takeaway.
Every day runs on a laptop CPU in a couple of minutes, so anyone can reproduce it.

**Author:** [Maxim Kirik](https://github.com/Mkirik1), AI / ML engineer, Astana.

## Index

| Day | Topic | Result |
|---|---|---|
| 001 | [Digits: classifier shootout](days/001-digits-classifier-shootout) | SVM 98.0% accuracy |
| 002 | [Edge detection: Sobel vs Canny vs Laplacian](days/002-edge-detection-compared) | Sobel F1 0.96 at σ=40 noise; Canny drops to 0.20 |
| 003 | [K-means colour quantisation](days/003-kmeans-colour-quantisation) | 32 colours: 27.7 dB PSNR at 21% of raw size |
| 004 | [PCA on digits: components for 95% variance](days/004-pca-digits-variance) | 28 of 64 components keep 95% variance, 96.1% accuracy |
| 005 | [Tiny neural network from scratch in NumPy](days/005-numpy-neural-net) | XOR solved; moons 94.3% test vs 84.7% logistic |
| 006 | [Hough transform: lines and circles](days/006-hough-lines-circles) | all 9 shapes found up to σ=60 noise; 364 false detections at σ=120 |
| 007 | [Image augmentation gallery with OpenCV](days/007-augmentation-gallery) | 150 digits: robustness to rotate+blur+noise 77.2% → 88.4% with augmentation |
| 008 | [Decision boundaries of 5 classifiers](days/008-decision-boundaries) | RBF SVM best all-rounder (0.914 mean); logistic falls to 0.41 on circles |
| 009 | [Optical flow (Farneback) on moving shapes](days/009-optical-flow-farneback) | 0.07 px EPE on moving objects (clean); 2.1 px over all pixels at noise σ=40 |
| 010 | [Anomaly detection with Isolation Forest (IIoT)](days/010-isolation-forest-iiot) | AUC 0.931 vs 0.717 z-score; window features lift stuck-sensor recall 0.12 → 0.53 |
| 011 | [Template matching: find a pattern in an image](days/011-template-matching) | CCOEFF_NORMED keeps ≥0.85 hit rate under every lighting change; multi-scale search lifts ±30% scale hits 0% → 100% |
| 012 | [2D views of digits: PCA vs t-SNE](days/012-tsne-digits) | t-SNE keeps 95.4% 5-NN accuracy in 2D (trust 0.986) vs 51.4% for PCA; perplexity 5–50 barely matters |
| 013 | [Gradient descent visualised: SGD, momentum, Adam](days/013-optimizers-2d) | Rosenbrock with noisy gradients: SGD stalls at loss 0.46, momentum and Adam reach ~1.6e-3; Adam hits 1e-3 in 5/5 runs |
| 014 | [Contours and shape classification](days/014-contour-shapes) | Contour features + random forest: 1.000 clean / 0.818 at noise std 200 vs 0.947 / 0.654 for the corner-count rule |
| 015 | [Time-series forecasting baselines](days/015-forecasting-baselines) | 24 h ahead: linear lag model MAE 1.32 vs 1.73 seasonal naive, 3.49 moving average, 4.51 naive |
| 016 | [Image denoising compared](days/016-image-denoising) | Gaussian noise: non-local means 32.2 dB PSNR (vs 28.3 bilateral); salt & pepper: median 29.0 dB, SSIM 0.97 |
| 017 | [Feature importance: MDI vs permutation + local explanations](days/017-permutation-importance) | MDI gives pure noise ~0.04 (same as real x3) and a correlated copy 0.224; test permutation importance puts noise at ~0 and ranks x0 > x1 > x2 > x3 |
| 018 | [Background subtraction (MOG2) on a generated video](days/018-background-subtraction-mog2) | MOG2 without shadows + cleanup: F1 0.967 vs 0.826 running average; absorbs a parked car within 18 frames |
| 019 | [Text classification with TF-IDF + linear model](days/019-tfidf-text-classification) | Random split says F1 1.000, unseen phrasing 0.625; at 10% typos char n-grams keep 0.560 vs 0.484 for words |
| 020 | [Calibrated probabilities: reliability diagrams](days/020-probability-calibration) | Sigmoid calibration cuts gradient boosting ECE 0.148 → 0.018 and decision cost 1.27 → 0.94; already-calibrated models gain nothing |
| 021 | [Morphology: cleaning a binary mask](days/021-morphology-mask-cleanup) | Open → close + area filter: IoU 0.945 vs 0.813 raw at noise 45, exact part count; a 7×7 kernel erases the 4 px bracket |
| 022 | [Cross-validation done right: data leakage](days/022-cv-data-leakage) | Feature selection before CV: 0.89 on pure noise vs 0.53 in a Pipeline (truth 0.49); KFold 0.99 vs GroupKFold 0.79 (new machines 0.72) |
| 023 | [Perspective transform: "scan" a document photo](days/023-perspective-document-scan) | Otsu page mask + line-fit corners: 0.5 px corner error, NCC 0.80 vs 0.92 oracle; Canny contours fail on 33/90 photos, no warp gives NCC ≈ 0 |
| 024 | [Clustering compared: k-means, DBSCAN, agglomerative](days/024-clustering-compared) | DBSCAN (k-NN eps rule) mean ARI 0.94 over 5 shapes vs Ward 0.69, k-means 0.58; single link is perfect on moons/circles but fails on touching blobs |
| 025 | [Keypoint smoothing: moving average vs Kalman filter](days/025-keypoint-smoothing) | Constant-velocity Kalman + outlier gating: RMSE 5.4 px vs 8.7 EMA, 8.9 moving average, 11.2 raw, with ~0 lag; offline RTS smoother 2.6 px |
| 026 | [Imbalanced data: class weights vs oversampling, PR curves](days/026-imbalanced-data) | With a tuned threshold the plain model ties oversampling (F1 0.47); class weights / SMOTE drop PR-AUC to 0.40 / 0.42 vs 0.47–0.48; F1 at 0.5 ranges 0.28–0.46 |
| 027 | [Histogram equalisation and CLAHE on low-light images](days/027-histogram-equalisation-clahe) | Noise is the real problem: global HE gives noise std 42 and edge F1 0.31; bilateral denoise + gamma + CLAHE reaches SSIM 0.66 / edge F1 0.82 vs 0.24 / 0.33 for CLAHE alone |
| 028 | [Recommender baseline: matrix factorisation on a toy ratings matrix](days/028-matrix-factorisation-recommender) | Biased MF (SGD) test RMSE 0.817 vs 1.160 biases-only, precision@10 0.92 vs 0.47 popularity; ALS is 45× faster and best at the true rank (k=4: 0.774) |
| 029 | [Zero-trust style trust score: logistic model with explanations on synthetic access logs](days/029-zero-trust-trust-score) | Logistic ROC-AUC 0.994 / PR-AUC 0.953 vs 0.992 / 0.944 for gradient boosting; deny < 50 stops 87.6% of attacks at 0.2% of benign, with a per-request explanation |
| 030 | [Sliding-window object detection with HOG + linear SVM (toy)](days/030-hog-svm-sliding-window) | AP@0.5 0.992 on 127 rings in 40 cluttered scenes; at score 0.5 precision 0.984 / recall 0.984 with 2 false positives, about 1 s per 192×192 scene |
| 031 | [Q-learning on a grid world](days/031-q-learning-grid-world) | Q-learning return −4.87 vs −4.70 optimum (value iteration), 99.9% goal rate after 3,000 episodes; SARSA −4.78 |
| 032 | [Fairness in RL: waiting-time reward on a traffic light](days/032-fair-traffic-light) | Fair reward cuts the side street's worst wait 38 → 28 steps vs a queue-only reward; mean wait 2.2 → 2.3 |
| 033 | [GRU vs 1D-CNN on keypoint sequences](days/033-gru-vs-cnn-keypoints) | Both ~98% on 6 gestures (flat logistic regression 18%); on later-onset gestures CNN keeps 0.985 vs GRU 0.948 |
| 034 | [Image hashing for near-duplicate detection](days/034-image-hashing-near-duplicates) | pHash best: AUC 1.000, 99.5% recall at 1% FPR; 6% crop is hardest (aHash recall 87%, dHash/pHash 97.5%) |
| 035 | [Hyperparameter search: grid vs random vs successive halving](days/035-hyperparameter-search) | All reach 0.980 test acc on digits SVM; successive halving ~6× faster than 8×8 grid (1.1 s vs 7.0 s) |
| 036 | [Camera calibration from synthetic chessboard views](days/036-camera-calibration) | k1,k2,p1,p2 model: 0.24 px RMS, focal error 0.02%; pinhole-only fit is 9.8% off in focal length |

## Run any day

```bash
pip install -r requirements.txt
cd days/001-digits-classifier-shootout
python main.py
```

Upcoming topics are in [PLAN.md](PLAN.md).
