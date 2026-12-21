# Day 024: Clustering compared: k-means, DBSCAN, agglomerative

**Question:** which clustering algorithm recovers the true groups when the clusters are not nice round blobs?

**Data:** five synthetic 2-D sets from scikit-learn (1,500 points each, standardised): round `blobs`, stretched `anisotropic` blobs, blobs of `varied` spread, two `moons`, nested `circles`.
k-means and agglomerative get the true cluster count; DBSCAN gets `min_samples=10` and an `eps` picked without labels (90th percentile of the 10-th nearest-neighbour distance).
Score: Adjusted Rand Index (1 = perfect, 0 = random).

| Method | blobs | anisotropic | varied | moons | circles | Mean ARI | Time (all 5) |
|---|---|---|---|---|---|---|---|
| k-means | **1.000** | 0.596 | 0.809 | 0.499 | -0.001 | 0.581 | 0.04 s |
| Agglomerative (Ward) | **1.000** | 0.825 | **0.961** | 0.668 | 0.000 | 0.691 | 0.15 s |
| Agglomerative (single link) | 0.570 | 0.000 | 0.000 | **1.000** | **1.000** | 0.514 | 0.05 s |
| **DBSCAN** | 0.933 | **0.908** | 0.900 | 0.966 | 0.982 | **0.938** | 0.03 s |

DBSCAN marks 0.9–4.9 % of points as noise (grey) and splits the anisotropic set into 4 clusters instead of 3.

![result](result.png)

**Takeaway:** k-means and Ward are perfect on round blobs but cut moons and rings in half; single linkage nails the non-convex shapes yet collapses as soon as clusters touch.
DBSCAN with a simple k-NN eps rule is the most robust all-rounder (mean ARI 0.94) without even being told the number of clusters, at the cost of a few "noise" points.

Run: `python main.py`
