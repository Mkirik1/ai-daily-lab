"""Day 019: Text classification with TF-IDF + linear model on a generated corpus.

Short factory maintenance tickets are generated and routed to one of five teams.
Each ticket = opening + fault phrase + (sometimes) a misleading remark about a part
that belongs to ANOTHER team + closing. Only the fault phrase defines the label.
Two ways to split the same corpus:
  random split   : the same fault phrases appear in train and test (only the filler differs)
  unseen phrases : every fault phrase in the test set is absent from training
The second one is the honest test: real people describe an old fault in new words.
We then add typos to the test tickets and compare word and character n-grams.
"""
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

N_TICKETS, N_FOLDS, REPEATS = 1500, 4, 5
TYPO_RATES = [0.0, 0.05, 0.1, 0.2, 0.3]        # share of letters that get corrupted

# 12 hand-written fault phrases per team
PHRASES = {
    "electrical": [
        "the breaker trips as soon as the motor starts", "there is no voltage on the main panel",
        "the fuse burned again after the power came back", "a cable is overheating near the control panel",
        "the motor draws too much current", "one phase is missing on the power supply",
        "sparks were seen inside the fuse box", "the relay clicks but the motor gets no power",
        "the insulation of the supply cable is melted", "voltage drops when the second motor starts",
        "the ground fault relay tripped twice", "the panel lights flicker and the breaker feels hot"],
    "mechanical": [
        "the bearing makes a loud grinding noise", "strong vibration on the gearbox at full speed",
        "the belt slips and smells of rubber", "the shaft is out of alignment",
        "the conveyor chain is loose and jumps", "the coupling between motor and pump is cracked",
        "grinding noise from the gearbox when it starts", "the roller is worn and the belt runs to one side",
        "a bolt on the bearing housing is broken", "the pump shaft wobbles and the vibration gets worse",
        "the gear teeth are worn and need grease", "the conveyor jams because a roller is stuck"],
    "hydraulic": [
        "oil is leaking under the press", "the cylinder moves slowly and loses pressure",
        "the hose burst and oil is on the floor", "pressure drops when the valve opens",
        "the pump cannot build up pressure", "the valve is stuck and the cylinder does not return",
        "there is air in the oil and the pump is noisy", "the seal of the cylinder is leaking",
        "the oil filter is blocked and the fluid is too hot", "the hose fitting drips fluid all the time",
        "fluid level in the tank is low again", "the press does not hold pressure over night"],
    "network": [
        "the gateway is offline and no data arrives", "the sensor loses connection every few minutes",
        "packets are lost between the switch and the server", "the wifi signal is weak near the press",
        "the controller does not answer to ping", "the switch port is down after the power cut",
        "the server cannot reach the gateway", "the connection times out when reading the sensor",
        "two devices have the same ip address", "the ethernet cable to the controller is unplugged",
        "data from the line arrives with a long delay", "the wireless link drops when the crane moves"],
    "software": [
        "the dashboard shows an error after the update", "the operator screen freezes after login",
        "the application crashes when saving a recipe", "the report has wrong values since the last update",
        "my password is rejected on the operator screen", "the alarm list on the screen is empty",
        "the program version on the controller is wrong", "the database is full and the report fails",
        "the recipe screen does not load", "the new user has no permission to open the report",
        "the application shows an old sensor value", "the login page gives an error message"],
}
# parts mentioned in misleading remarks ("we already checked the ...")
PARTS = {
    "electrical": ["breaker", "fuse", "power supply", "relay", "voltage"],
    "mechanical": ["bearing", "belt", "gearbox", "shaft", "roller"],
    "hydraulic": ["valve", "hose", "oil level", "cylinder", "pressure"],
    "network": ["gateway", "switch", "connection", "server", "wifi"],
    "software": ["dashboard", "application", "login", "report", "screen"],
}
OPEN = ["hello team", "good morning", "urgent", "please help", "from the night shift", "line {n} again",
        "machine {n} stopped", "since this morning", "second time this week", "hi"]
REMARK = ["we already checked the {p} and it is fine", "the {p} was replaced last week", "the {p} looks ok", "it is not the {p}"]
CLOSE = ["please send someone", "production is waiting", "thanks", "we need it before {n} pm", "can you check today",
         "the line is stopped", "not critical but please look", "call me on extension {n}"]
LABELS = list(PHRASES)


def make_corpus(rng):
    """Unique tickets with their label and the id (0-11) of the fault phrase used."""
    seen, texts, y, phrase_id = set(), [], [], []
    while len(texts) < N_TICKETS:
        label = len(texts) % len(LABELS)
        pid = int(rng.integers(12))
        parts = [rng.choice(OPEN), PHRASES[LABELS[label]][pid]]
        if rng.random() < 0.6:                     # 60% of tickets name a part of another team
            other = rng.choice([k for k in LABELS if k != LABELS[label]])
            parts.append(rng.choice(REMARK).format(p=rng.choice(PARTS[other])))
        parts.append(rng.choice(CLOSE))
        text = ", ".join(parts).replace("{n}", str(rng.integers(1, 9)))
        if text not in seen:                       # no exact duplicates
            seen.add(text)
            texts.append(text), y.append(label), phrase_id.append(pid)
    return np.array(texts, dtype=object), np.array(y), np.array(phrase_id)


def add_typos(text, rate, rng):
    """Corrupt letters: drop, double, replace, or swap with the next character."""
    out, i, letters = [], 0, "abcdefghijklmnopqrstuvwxyz"
    while i < len(text):
        c = text[i]
        if c.isalpha() and rng.random() < rate:
            kind = rng.integers(4)
            if kind == 1:
                out.append(c + c)
            elif kind == 2:
                out.append(letters[rng.integers(26)])
            elif kind == 3 and i + 1 < len(text):
                out.append(text[i + 1] + c)
                i += 1
        else:
            out.append(c)
        i += 1
    return "".join(out)


MODELS = {
    "Majority class": lambda: make_pipeline(CountVectorizer(), DummyClassifier()),
    "Word counts + naive Bayes": lambda: make_pipeline(CountVectorizer(), MultinomialNB()),
    "Word TF-IDF + logistic": lambda: make_pipeline(
        TfidfVectorizer(sublinear_tf=True), LogisticRegression(C=10, max_iter=1000)),
    "Word 1-2-gram TF-IDF + linear SVM": lambda: make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LinearSVC()),
    "Char 2-5-gram TF-IDF + logistic": lambda: make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        LogisticRegression(C=10, max_iter=1000)),
}

# ---------------------------------------------------------------- run
# scores[split][model] -> one macro F1 per corpus; predictions are pooled over the folds
scores = {s: {m: [] for m in MODELS} for s in ("random", "unseen")}
typo = {m: np.zeros((REPEATS, len(TYPO_RATES))) for m in MODELS}
clean_remark = {m: [[], []] for m in MODELS}       # accuracy without / with a misleading remark
seconds = dict.fromkeys(MODELS, 0.0)
cm = np.zeros((5, 5), int)
CM_MODEL = "Word TF-IDF + logistic"

for rep in range(REPEATS):
    rng = np.random.default_rng(190 + rep)
    X, y, pid = make_corpus(rng)
    noisy = {r: np.array([add_typos(t, r, rng) for t in X], dtype=object) for r in TYPO_RATES}
    has_remark = np.array([t.count(",") == 3 for t in X])

    random_folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=rep).split(X, y))
    # shuffle the 12 phrases of each team, then hold out 3 of them per fold
    fold_of = np.stack([rng.permutation(12) % N_FOLDS for _ in LABELS])[y, pid]
    unseen_folds = [(np.where(fold_of != f)[0], np.where(fold_of == f)[0]) for f in range(N_FOLDS)]

    for name, build in MODELS.items():
        pred = np.empty(len(y), int)
        for tr, te in random_folds:
            pred[te] = build().fit(X[tr], y[tr]).predict(X[te])
        scores["random"][name].append(f1_score(y, pred, average="macro"))

        preds = np.empty((len(TYPO_RATES), len(y)), int)
        t0 = time.perf_counter()
        for tr, te in unseen_folds:
            model = build().fit(X[tr], y[tr])      # always trained on clean text
            for i, r in enumerate(TYPO_RATES):
                preds[i, te] = model.predict(noisy[r][te])
        seconds[name] += time.perf_counter() - t0
        typo[name][rep] = [f1_score(y, p, average="macro") for p in preds]
        scores["unseen"][name].append(typo[name][rep, 0])
        ok = preds[0] == y
        clean_remark[name][0].append(ok[~has_remark].mean())
        clean_remark[name][1].append(ok[has_remark].mean())
        if name == CM_MODEL:
            cm += confusion_matrix(y, preds[0])

print("Example tickets:")
for t, l in zip(X[:5], y[:5]):
    print(f"  [{LABELS[l]}] {t}")
print("  with 10% typos:", noisy[0.1][0])

print(f"\nMacro F1, mean +- std over {REPEATS} corpora of {N_TICKETS} tickets")
print(f"{'model':<36}{'random split':>16}{'unseen phrases':>18}{'no remark':>11}{'remark':>9}{'CV s':>7}")
for m in MODELS:
    a, b = scores["random"][m], scores["unseen"][m]
    print(f"{m:<36}{np.mean(a):>8.3f} +-{np.std(a):.3f}{np.mean(b):>10.3f} +-{np.std(b):.3f}"
          f"{np.mean(clean_remark[m][0]):>10.3f}{np.mean(clean_remark[m][1]):>10.3f}{seconds[m] / REPEATS:>7.2f}")

print("\nMacro F1 on unseen phrases vs typo rate")
print(f"{'model':<36}" + "".join(f"{r:>8.0%}" for r in TYPO_RATES))
for m in MODELS:
    print(f"{m:<36}" + "".join(f"{v:>8.3f}" for v in typo[m].mean(axis=0)))

# strongest words per team, from a model trained on the whole last corpus
final = MODELS[CM_MODEL]().fit(X, y)
words, coef = final[0].get_feature_names_out(), final[1].coef_
top = {l: [(words[j], coef[i, j]) for j in np.argsort(coef[i])[::-1][:5]] for i, l in enumerate(LABELS)}
print("\nStrongest words:")
for l, ws in top.items():
    print(f"  {l:<11}" + ", ".join(f"{w} {c:.1f}" for w, c in ws))
print("\nConfusion (rows = true), unseen phrases:\n", cm)

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
names = list(MODELS)[1:]
colors = ["#a0aec0", "#2b6cb0", "#63b3ed", "#dd6b20"]

ax, pos = axes[0, 0], np.arange(len(names))
for off, split, c in ((-0.2, "random", "#cbd5e0"), (0.2, "unseen", "#2b6cb0")):
    mean = [np.mean(scores[split][m]) for m in names]
    ax.barh(pos + off, mean, 0.38, xerr=[np.std(scores[split][m]) for m in names], color=c,
            label={"random": "random split (phrases leak)", "unseen": "unseen phrases"}[split])
    for p, v in zip(pos, mean):
        ax.text(0.02, p + off, f"{v:.3f}", va="center", fontsize=9, color="white" if split == "unseen" else "black")
ax.set_yticks(pos, [m.replace(" + ", "\n+ ") for m in names], fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0, 1.05)
ax.set_xlabel("macro F1")
ax.set_title("Same corpus, two ways to split it")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

ax = axes[0, 1]
for m, c in zip(names, colors):
    ax.plot(np.array(TYPO_RATES) * 100, typo[m].mean(axis=0), "o-", color=c, label=m)
ax.axhline(0.2, color="k", ls=":", lw=1, label="random guess (0.2)")
ax.set_xlabel("corrupted letters in test tickets, %")
ax.set_ylabel("macro F1 (unseen phrases)")
ax.set_ylim(0, 1)
ax.set_title("Robustness to typos (trained on clean text)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

ax = axes[1, 0]
share = cm / cm.sum(axis=1, keepdims=True)
ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{share[i, j]:.2f}", ha="center", va="center", color="white" if share[i, j] > 0.5 else "black")
ax.set_xticks(range(5), LABELS, fontsize=9)
ax.set_yticks(range(5), LABELS, fontsize=9)
ax.set_xlabel("predicted team")
ax.set_ylabel("true team")
ax.set_title(f"{CM_MODEL}, unseen phrases")

ax, p, ticks = axes[1, 1], 0, []
for l, c in zip(LABELS, ["#d69e2e", "#718096", "#2b6cb0", "#38a169", "#805ad5"]):
    for w, v in top[l]:
        ax.barh(p, v, color=c, label=l if w == top[l][0][0] else None)
        ticks.append(w)
        p += 1
ax.set_yticks(range(p), ticks, fontsize=8)
ax.invert_yaxis()
ax.set_xlim(0, 7)                              # room for the legend
ax.set_xlabel("logistic regression weight")
ax.set_title("Strongest words per team")
ax.legend(fontsize=8)

fig.suptitle("Day 019 - routing maintenance tickets with TF-IDF + linear models", fontsize=13)
fig.tight_layout()
fig.savefig("result.png", dpi=110)
print("\nsaved result.png")
