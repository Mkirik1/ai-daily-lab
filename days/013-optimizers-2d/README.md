# Day 013: Gradient descent visualised: SGD, momentum, Adam on 2D loss surfaces

**Question:** with noisy (mini-batch-like) gradients, how do plain SGD, heavy-ball momentum and Adam behave on loss surfaces that are hard in different ways?

**Data:** three analytic 2D functions, no dataset: an ill-conditioned bowl `0.5(x² + 50y²)`, the Rosenbrock banana valley, and Himmelblau (four minima, start near the central ridge).
Exact gradients plus Gaussian noise (σ = 0.5). Each optimizer gets its own learning-rate grid search (17 values, 1e-4…1) per surface; the best rate is chosen by median loss over the last 50 of 600 steps across 5 noise seeds.

| Surface | Optimizer | Best lr | Final loss (median) | Steps to loss < 1e-3 (median, runs reaching) |
|---|---|---|---|---|
| Ill-conditioned bowl | SGD | 0.0100 | 1.16e-03 | 405 (5/5) |
| Ill-conditioned bowl | Momentum | 0.0010 | 1.19e-03 | 403 (5/5) |
| Ill-conditioned bowl | **Adam** | 0.0316 | **6.70e-04** | **314 (5/5)** |
| Rosenbrock | SGD | 0.0018 | 4.62e-01 | – (0/5) |
| Rosenbrock | Momentum | 0.0010 | 1.57e-03 | 525 (3/5) |
| Rosenbrock | **Adam** | 0.1778 | 1.62e-03 | **524 (5/5)** |
| Himmelblau | SGD | 0.0006 | 6.15e-05 | 382 (5/5) |
| Himmelblau | **Momentum** | 0.0001 | 5.49e-05 | **249 (5/5)** |
| Himmelblau | Adam | 0.0100 | 3.71e-05 | 385 (5/5) |

![result](result.png)

**Takeaway:** on the curved Rosenbrock valley plain SGD is stuck far from the minimum after 600 steps (loss 0.46), while momentum and Adam both crawl down the valley to ~1e-3; on the easier surfaces all three end at the same noise floor and differ mainly in speed.
Adam's per-coordinate scaling lets it use a much larger step (0.18 vs 0.001 on Rosenbrock), and from the same start it rolled into a different Himmelblau minimum than SGD and momentum - the optimizer, not just the surface, decides where you land.

Run: `python main.py` (about 5 s on CPU)
