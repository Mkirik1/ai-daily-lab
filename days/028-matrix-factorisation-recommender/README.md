# Day 028: Recommender baseline: matrix factorisation on a toy ratings matrix

**Question:** how much does matrix factorisation beat simple bias baselines at predicting held-out ratings, and how many latent factors does it need?

**Data:** synthetic 400 users × 250 items, 1–5 stars generated from a hidden rank-4 taste model + user/item biases + noise.
8% of cells observed (popular items rated more often); 6,400 train / 1,600 test ratings.

| Model | Test RMSE | Precision@10 (liked = ≥ 4) | Fit time |
|---|---|---|---|
| Global mean | 1.247 | – | 0.00 s |
| Popularity | – | 0.469 | 0.00 s |
| User + item biases | 1.160 | 0.789 | 0.00 s |
| **Biased MF, SGD (k=8, 100 epochs)** | **0.817** | **0.923** | 3.15 s |
| MF on bias residuals, ALS (k=8, 15 iters) | 0.863 | 0.917 | 0.07 s |
| ALS with the true rank k=4 | 0.774 | – | – |
| Oracle (noise-free true model) | 0.519 | 0.997 | – |

ALS rank sweep (test RMSE): k=1 1.081, k=2 0.965, **k=4 0.774**, k=8 0.868, k=16 0.907, k=32 0.899.

![result](result.png)

**Takeaway:** latent factors cut rating error by ~30% vs biases and lift precision@10 from 0.79 to 0.92, while popularity is no better than random (base rate 0.48).
ALS converges in a few iterations and is ~45× faster than SGD; its test error is lowest exactly at the true rank, and extra factors start fitting noise.

Run: `python main.py`
