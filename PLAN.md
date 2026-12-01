# Plan

One topic per day, in order. The daily job takes the first unchecked line, builds it, then ticks it.
Each day must run on CPU in under ~2 minutes, use only pip packages and built-in or synthetic data
(scikit-learn datasets, OpenCV sample images, generated data), and save at least one result image.

- [x] 001 Digits: classifier shootout (logistic regression vs SVM vs random forest, confusion matrix)
- [x] 002 Edge detection compared: Sobel vs Canny vs Laplacian on a synthetic scene
- [x] 003 K-means colour quantisation of an image
- [x] 004 PCA on handwritten digits: how many components keep 95% variance
- [ ] 005 Tiny neural network from scratch in NumPy (XOR and moons)
- [ ] 006 Hough transform: finding lines and circles
- [ ] 007 Image augmentation gallery with OpenCV (flip, rotate, blur, noise, colour jitter)
- [ ] 008 Decision boundaries of 5 classifiers on toy data
- [ ] 009 Optical flow (Farneback) on a generated moving-shapes video
- [ ] 010 Anomaly detection with Isolation Forest on sensor-like data (IIoT)
- [ ] 011 Template matching: find a pattern in an image
- [ ] 012 t-SNE vs UMAP-style views of digits (t-SNE only if UMAP not installed)
- [ ] 013 Gradient descent visualised: SGD, momentum, Adam on a 2D loss surface
- [ ] 014 Contours and shape classification (circle / square / triangle)
- [ ] 015 Time-series forecasting baseline: naive vs moving average vs linear model
- [ ] 016 Image denoising: Gaussian, median, bilateral, non-local means compared
- [ ] 017 Feature importance and SHAP-style explanations with permutation importance
- [ ] 018 Background subtraction (MOG2) on a generated video
- [ ] 019 Text classification with TF-IDF + linear model on a small generated corpus
- [ ] 020 Calibrated probabilities: reliability diagram before and after calibration
- [ ] 021 Morphological operations: cleaning a binary mask
- [ ] 022 Cross-validation done right: data leakage demo
- [ ] 023 Perspective transform: "scan" a document photo (synthetic)
- [ ] 024 Clustering compared: k-means, DBSCAN, agglomerative
- [ ] 025 Hand-pose style keypoint smoothing: moving average vs Kalman filter on noisy tracks
- [ ] 026 Imbalanced data: class weights vs oversampling, PR curves
- [ ] 027 Histogram equalisation and CLAHE on low-light images
- [ ] 028 Recommender baseline: matrix factorisation on a toy ratings matrix
- [ ] 029 Zero-trust style trust score: logistic model with explanations on synthetic access logs
- [ ] 030 Sliding-window object detection with HOG + linear SVM (toy)
- [ ] 031 Reinforcement learning: Q-learning on a grid world
- [ ] 032 Fairness in RL: waiting-time fairness reward on a toy traffic light
- [ ] 033 Sequence model on keypoint-like sequences: GRU vs 1D-CNN (PyTorch if installed, else NumPy)
- [ ] 034 Image hashing for near-duplicate detection
- [ ] 035 Hyperparameter search: grid vs random vs successive halving
