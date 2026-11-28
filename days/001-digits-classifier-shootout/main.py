"""Day 001: which classic model reads handwritten digits best?"""
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
    "Random forest": RandomForestClassifier(n_estimators=300, random_state=42),
}

results = {}
for name, model in models.items():
    t = time.time()
    model.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, model.predict(X_te))
    results[name] = (acc, time.time() - t)
    print(f"{name:20s} accuracy={acc:.4f}  train+predict={results[name][1]:.2f}s")

best = max(results, key=lambda k: results[k][0])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
names = list(results)
axes[0].barh(names, [results[n][0] for n in names], color=["#60a5fa", "#4ade80", "#fbbf24"])
axes[0].set_xlim(0.9, 1.0)
axes[0].set_title("Test accuracy")
for i, n in enumerate(names):
    axes[0].text(results[n][0] + 0.002, i, f"{results[n][0]:.3f}", va="center")
ConfusionMatrixDisplay.from_estimator(models[best], X_te, y_te, ax=axes[1], colorbar=False, cmap="Blues")
axes[1].set_title(f"Confusion matrix: {best}")
plt.tight_layout()
plt.savefig("result.png", dpi=120)
print("best:", best)
