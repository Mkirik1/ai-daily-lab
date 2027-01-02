# Plan

One topic per day, in order. The daily job takes the first unchecked line, builds it, then ticks it.
Each day must run on CPU in under ~2 minutes, use only pip packages and built-in or synthetic data
(scikit-learn datasets, OpenCV sample images, generated data), and save at least one result image.

- [x] 001 Digits: classifier shootout (logistic regression vs SVM vs random forest, confusion matrix)
- [x] 002 Edge detection compared: Sobel vs Canny vs Laplacian on a synthetic scene
- [x] 003 K-means colour quantisation of an image
- [x] 004 PCA on handwritten digits: how many components keep 95% variance
- [x] 005 Tiny neural network from scratch in NumPy (XOR and moons)
- [x] 006 Hough transform: finding lines and circles
- [x] 007 Image augmentation gallery with OpenCV (flip, rotate, blur, noise, colour jitter)
- [x] 008 Decision boundaries of 5 classifiers on toy data
- [x] 009 Optical flow (Farneback) on a generated moving-shapes video
- [x] 010 Anomaly detection with Isolation Forest on sensor-like data (IIoT)
- [x] 011 Template matching: find a pattern in an image
- [x] 012 t-SNE vs UMAP-style views of digits (t-SNE only if UMAP not installed)
- [x] 013 Gradient descent visualised: SGD, momentum, Adam on a 2D loss surface
- [x] 014 Contours and shape classification (circle / square / triangle)
- [x] 015 Time-series forecasting baseline: naive vs moving average vs linear model
- [x] 016 Image denoising: Gaussian, median, bilateral, non-local means compared
- [x] 017 Feature importance and SHAP-style explanations with permutation importance
- [x] 018 Background subtraction (MOG2) on a generated video
- [x] 019 Text classification with TF-IDF + linear model on a small generated corpus
- [x] 020 Calibrated probabilities: reliability diagram before and after calibration
- [x] 021 Morphological operations: cleaning a binary mask
- [x] 022 Cross-validation done right: data leakage demo
- [x] 023 Perspective transform: "scan" a document photo (synthetic)
- [x] 024 Clustering compared: k-means, DBSCAN, agglomerative
- [x] 025 Hand-pose style keypoint smoothing: moving average vs Kalman filter on noisy tracks
- [x] 026 Imbalanced data: class weights vs oversampling, PR curves
- [x] 027 Histogram equalisation and CLAHE on low-light images
- [x] 028 Recommender baseline: matrix factorisation on a toy ratings matrix
- [x] 029 Zero-trust style trust score: logistic model with explanations on synthetic access logs
- [x] 030 Sliding-window object detection with HOG + linear SVM (toy)
- [x] 031 Reinforcement learning: Q-learning on a grid world
- [x] 032 Fairness in RL: waiting-time fairness reward on a toy traffic light
- [x] 033 Sequence model on keypoint-like sequences: GRU vs 1D-CNN (PyTorch if installed, else NumPy)
- [x] 034 Image hashing for near-duplicate detection
- [x] 035 Hyperparameter search: grid vs random vs successive halving
- [x] 036 Camera calibration from synthetic chessboard views: recover intrinsics and lens distortion
- [ ] 037 Predictive maintenance: remaining-useful-life regression on synthetic sensor degradation
- [ ] 038 Gaussian process regression: uncertainty bands with different kernels
- [ ] 039 Watershed segmentation of touching objects (synthetic coins)
- [ ] 040 Multi-armed bandits: epsilon-greedy vs UCB vs Thompson sampling
- [ ] 041 Autoencoder anomaly detection on digits (MLP reconstruction error)
- [ ] 042 Kalman filter vs particle filter for 2D object tracking
- [ ] 043 Stereo block matching: depth from a synthetic stereo pair
- [ ] 044 Concept drift detection in a sensor stream: Page-Hinkley vs sliding-window test
- [ ] 045 Semi-supervised learning: label spreading with 1% labels on digits
