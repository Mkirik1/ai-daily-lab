# Day 012: 2D views of digits: PCA vs t-SNE

**Question:** how much of the structure of 64-dim handwritten digits survives a squeeze to 2D, and does t-SNE's perplexity matter?

**Data:** scikit-learn `load_digits` (1,797 images, 10 classes), standardised. UMAP is used only if `umap-learn` is installed (it was not in this run).
Quality metrics: 5-NN accuracy (5-fold CV) computed *inside* the 2D map, and trustworthiness (k=10: are 2D neighbours real 64-dim neighbours?).

| Method | kNN acc in 2D | Trustworthiness | Time |
|---|---|---|---|
| PCA | 0.514 | 0.816 | 0.02 s |
| t-SNE, perplexity 5 | 0.952 | 0.982 | 4.44 s |
| **t-SNE, perplexity 30** | **0.954** | **0.986** | 5.17 s |
| t-SNE, perplexity 50 | 0.948 | 0.986 | 6.06 s |
| *Reference: kNN on original 64 dims* | *0.944* | – | – |

![result](result.png)

**Takeaway:** two linear PCA axes mix most digits together (kNN 0.51), while t-SNE gives ten clean islands whose local neighbourhoods are as useful as the raw 64 dims.
Perplexity barely changes the scores here; low perplexity mostly fragments clusters into small sub-islands. Note that t-SNE was fitted on all points (unsupervised), so the 2D kNN score is a structure measure, not a deployable classifier.

Run: `python main.py`
