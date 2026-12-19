# Day 022: Cross-validation done right — a data leakage demo

**Question:** how badly can a cross-validation score lie when information from the test folds leaks into training, and does the fixed setup match the score on truly new data?

**Data:** two generated datasets, each with a fresh dataset from the same generator as the "truth" check.
1. *Pure noise:* 100 rows × 5,000 Gaussian features, labels are coin flips (true accuracy is 50%). Pick the top 20 features with `SelectKBest`, then logistic regression, 5-fold stratified CV. 10 repeats; fresh set = 1,000 new rows.
2. *Repeated measurements:* 40 machines × 15 noisy measurements, 10 features. Each machine has a strong personal fingerprint; the fault label only shifts feature 0. Random forest (200 trees), 5-fold CV; fresh set = 200 new machines.

| Case | Setup | CV accuracy | Fresh-data accuracy |
|---|---|---|---|
| Noise | Select features on all data, then CV (leaky) | 0.888 ± 0.028 | 0.494 |
| Noise | **Selection inside a `Pipeline`** | **0.535 ± 0.047** | 0.494 |
| Machines | `KFold` (same machine in train and test) | 0.990 ± 0.008 | 0.715 |
| Machines | **`GroupKFold` by machine** | **0.787 ± 0.079** | 0.715 |

![result](result.png)

**Takeaway:** selecting features before CV made pure noise look 89% accurate; putting every fitted step inside the pipeline brings the CV score back near the 49% truth.
With repeated measurements, plain KFold says 0.99 because the forest memorises machines; GroupKFold gives 0.79, much closer to the 0.72 on unseen machines (with only 40 groups it is still a bit optimistic and noisy).

Run: `python main.py` (about 5 s on CPU)

```bash
pip install -r requirements.txt
cd days/022-cv-data-leakage
python main.py
```
