"""Day 022: Cross-validation done right - a data leakage demo.

Two classic ways to fool yourself with cross-validation:

1. Feature-selection leakage: pick the "best" features on the whole dataset,
   then cross-validate. With pure-noise data (labels are random coin flips)
   the CV score still looks great, because the selector already saw the
   test folds. Putting the selector inside a Pipeline fixes it.

2. Group leakage: several noisy measurements per machine (subject). Plain
   KFold puts measurements of the same machine in train and test, so the
   model memorises machines instead of learning the signal. GroupKFold
   keeps every machine on one side of the split.

For both cases we also score on a fresh dataset from the same generator,
which is the honest "real-world" number the CV score should predict.
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
N_REPEATS = 10  # repeat case 1 with different noise datasets to show the spread


# ---------------------------------------------------------------- case 1
def noise_dataset(rng, n=100, p=5000):
    """Pure noise: features and labels are independent, true accuracy = 50%."""
    X = rng.normal(size=(n, p))
    y = rng.integers(0, 2, size=n)
    return X, y


def case_feature_selection():
    rng = np.random.default_rng(SEED)
    leaky, proper, fresh = [], [], []
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for _ in range(N_REPEATS):
        X, y = noise_dataset(rng)
        X_new, y_new = noise_dataset(rng, n=1000)

        # WRONG: selector fitted on all rows, including future test folds.
        sel = SelectKBest(f_classif, k=20).fit(X, y)
        clf = LogisticRegression(max_iter=1000)
        leaky.append(cross_val_score(clf, sel.transform(X), y, cv=cv).mean())

        # RIGHT: selection is part of the model, refitted inside every fold.
        pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
        proper.append(cross_val_score(pipe, X, y, cv=cv).mean())

        # Honest check: train on all 100 rows, score on 1000 brand-new rows.
        pipe.fit(X, y)
        fresh.append(pipe.score(X_new, y_new))
    return np.array(leaky), np.array(proper), np.array(fresh)


# ---------------------------------------------------------------- case 2
def machine_dataset(rng, n_machines=40, per_machine=15, p=10):
    """Each machine has a strong personal fingerprint and one label (faulty or not).

    The label shifts only feature 0, and the shift is small next to the fingerprints, so a model that memorises
    fingerprints looks great on seen machines and fails on new ones.
    """
    fingerprint = rng.normal(scale=3.0, size=(n_machines, p))
    labels = rng.integers(0, 2, size=n_machines)
    fingerprint[:, 0] += 2.5 * (2 * labels - 1)  # modest real signal
    X = np.repeat(fingerprint, per_machine, axis=0) + rng.normal(scale=0.5, size=(n_machines * per_machine, p))
    y = np.repeat(labels, per_machine)
    groups = np.repeat(np.arange(n_machines), per_machine)
    return X, y, groups


def case_groups():
    rng = np.random.default_rng(SEED + 1)
    X, y, groups = machine_dataset(rng)
    X_new, y_new, _ = machine_dataset(rng, n_machines=200)
    model = make_pipeline(StandardScaler(), RandomForestClassifier(200, random_state=SEED, n_jobs=-1))

    kfold = cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=SEED))
    gkf = cross_val_score(model, X, y, cv=GroupKFold(5), groups=groups)
    model.fit(X, y)
    fresh = model.score(X_new, y_new)
    return kfold, gkf, fresh


def main():
    t0 = time.time()
    leaky, proper, fresh1 = case_feature_selection()
    kfold, gkf, fresh2 = case_groups()

    print("Case 1: feature selection on 100 rows x 5000 pure-noise features (10 repeats)")
    print(f"  leaky CV   : {leaky.mean():.3f} +/- {leaky.std():.3f}")
    print(f"  pipeline CV: {proper.mean():.3f} +/- {proper.std():.3f}")
    print(f"  fresh data : {fresh1.mean():.3f} +/- {fresh1.std():.3f}")
    print("Case 2: 40 machines x 15 measurements, random forest")
    print(f"  KFold CV     : {kfold.mean():.3f} +/- {kfold.std():.3f}")
    print(f"  GroupKFold CV: {gkf.mean():.3f} +/- {gkf.std():.3f}")
    print(f"  fresh machines (200): {fresh2:.3f}")

    # ------------------------------------------------------------ plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = ["#d1495b", "#2e86ab", "#6c757d"]

    ax = axes[0]
    data = [leaky, proper, fresh1]
    labels = ["Select on all data\nthen CV (leaky)", "Select inside\nPipeline CV", "Fresh data\n(truth)"]
    for i, (d, c) in enumerate(zip(data, colors)):
        jitter = np.random.default_rng(i).uniform(-0.12, 0.12, len(d))
        ax.scatter(np.full(len(d), i) + jitter, d, color=c, alpha=0.7, s=30)
        ax.hlines(d.mean(), i - 0.25, i + 0.25, color=c, lw=3)
        ax.text(i + 0.28, d.mean(), f"{d.mean():.2f}", va="center", color=c, fontweight="bold")
    ax.axhline(0.5, color="black", ls=":", lw=1)
    ax.set_xticks(range(3), labels)
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylim(0.3, 1.05)
    ax.set_ylabel("accuracy")
    ax.set_title("Case 1: pure noise, labels are coin flips")

    ax = axes[1]
    data = [kfold, gkf, np.array([fresh2])]
    labels = ["KFold\n(machines leak)", "GroupKFold", "200 new machines\n(truth)"]
    for i, (d, c) in enumerate(zip(data, colors)):
        ax.bar(i, d.mean(), color=c, alpha=0.85, yerr=d.std() if len(d) > 1 else None, capsize=6)
        top = d.mean() + (d.std() if len(d) > 1 else 0)
        ax.text(i, top + 0.03, f"{d.mean():.2f}", ha="center", color=c, fontweight="bold")
    ax.axhline(0.5, color="black", ls=":", lw=1)
    ax.set_xticks(range(3), labels)
    ax.set_ylim(0, 1.1)
    ax.set_title("Case 2: repeated measurements per machine")

    fig.suptitle("Cross-validation leakage: the CV score should match the fresh-data score", fontsize=13)
    fig.tight_layout()
    fig.savefig("result.png", dpi=120)
    print(f"Saved result.png in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
