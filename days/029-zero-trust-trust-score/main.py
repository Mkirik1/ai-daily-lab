"""Day 029: Zero-trust style trust score.

Every access request gets a trust score in [0, 100] from a logistic model,
and every score comes with an explanation: how much each signal pushed the
log-odds of "malicious" up or down. We compare against a gradient-boosting
model to see how much accuracy the explainable model gives up, and turn the
score into an allow / step-up MFA / deny policy.

All data is synthetic access logs, generated below.
"""
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RNG = np.random.default_rng(29)
N = 20_000

FEATURES = [
    "new_device",          # first time this device is seen for the user
    "geo_km",              # distance from the user's usual location
    "off_hours",           # request outside 07:00-20:00 local time
    "failed_logins_24h",   # failed attempts in the last 24 h
    "mfa_passed",          # MFA succeeded in this session
    "privileged_target",   # admin / finance / prod resource
    "anon_network",        # Tor / anonymising proxy
    "req_per_min",         # request rate of the session
]


def make_logs(n):
    """Synthetic access logs. Attacks are ~4% and shift several signals."""
    attack = RNG.random(n) < 0.04
    a = attack.astype(float)
    X = np.column_stack([
        RNG.random(n) < 0.08 + 0.45 * a,                        # new_device
        RNG.lognormal(2.0 + 2.2 * a, 1.0),                      # geo_km
        RNG.random(n) < 0.15 + 0.35 * a,                        # off_hours
        RNG.poisson(0.3 + 2.5 * a),                             # failed logins
        RNG.random(n) < 0.85 - 0.50 * a,                        # mfa_passed
        RNG.random(n) < 0.10 + 0.30 * a,                        # privileged
        RNG.random(n) < 0.01 + 0.15 * a,                        # anon network
        RNG.gamma(2.0 + 2.0 * a, 3.0),                          # req/min
    ]).astype(float)
    X[:, 1] = np.log1p(X[:, 1])  # log distance: heavy-tailed raw feature
    return X, attack.astype(int)


X, y = make_logs(N)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)

# --- Models -----------------------------------------------------------------
logit = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)

results = {}
for name, model in [("Logistic (explainable)", logit), ("Gradient boosting", gbm)]:
    t0 = time.perf_counter()
    model.fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]
    results[name] = dict(p=p, auc=roc_auc_score(y_te, p),
                         ap=average_precision_score(y_te, p),
                         t=time.perf_counter() - t0)
    print(f"{name:24s} ROC-AUC {results[name]['auc']:.3f}  PR-AUC {results[name]['ap']:.3f}"
          f"  fit+pred {results[name]['t']:.2f}s")

# --- Trust score + policy -----------------------------------------------------
p_mal = results["Logistic (explainable)"]["p"]
trust = 100 * (1 - p_mal)
# Policy thresholds on the trust score
ALLOW, STEP_UP = 90, 50  # >=90 allow, 50..90 step-up MFA, <50 deny
policy = np.where(trust >= ALLOW, "allow", np.where(trust >= STEP_UP, "step-up", "deny"))
print("\nPolicy (trust >= 90 allow, 50-90 step-up MFA, < 50 deny):")
policy_rows = []
for action in ["allow", "step-up", "deny"]:
    m = policy == action
    share = m.mean()
    att_caught = (m & (y_te == 1)).sum() / y_te.sum()
    benign = (m & (y_te == 0)).sum() / (y_te == 0).sum()
    policy_rows.append((action, share, att_caught, benign))
    print(f"  {action:8s} {share:6.1%} of requests | {att_caught:6.1%} of attacks | {benign:6.1%} of benign")

# --- Explanations ---------------------------------------------------------------
scaler = logit.named_steps["standardscaler"]
lr = logit.named_steps["logisticregression"]
coef = lr.coef_[0]


def explain(x):
    """Per-feature contribution to log-odds of malicious vs. an average request."""
    z = (x - scaler.mean_) / scaler.scale_
    return coef * z


print("\nStandardised coefficients (log-odds per 1 std):")
for f, c in sorted(zip(FEATURES, coef), key=lambda t: -abs(t[1])):
    print(f"  {f:18s} {c:+.2f}")

# Explain a borderline case: the attack whose trust is closest to the middle
# of the step-up band (these are the requests an analyst would ask "why?" about)
idx = int(np.argmin(np.where(y_te == 1, np.abs(trust - 70), np.inf)))
contrib = explain(X_te[idx])
print(f"\nExplained request #{idx}: trust {trust[idx]:.1f} (label: attack)")
for f, c in sorted(zip(FEATURES, contrib), key=lambda t: -abs(t[1]))[:4]:
    print(f"  {f:18s} {c:+.2f}")

# --- Figure ---------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(12, 9))

for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_te, r["p"])
    ax[0, 0].plot(fpr, tpr, label=f"{name} (AUC {r['auc']:.3f})")
ax[0, 0].plot([0, 1], [0, 1], "k:", lw=0.8)
ax[0, 0].set(title="ROC on held-out access logs", xlabel="false positive rate",
             ylabel="true positive rate")
ax[0, 0].legend(loc="lower right")

bins = np.linspace(0, 100, 41)
ax[0, 1].hist(trust[y_te == 0], bins=bins, alpha=0.6, density=True, label="benign")
ax[0, 1].hist(trust[y_te == 1], bins=bins, alpha=0.6, density=True, label="attack")
for th in (STEP_UP, ALLOW):
    ax[0, 1].axvline(th, color="k", ls="--", lw=0.8)
ax[0, 1].set(title="Trust score by label (dashed: deny | step-up | allow)",
             xlabel="trust score", ylabel="density", yscale="log")
ax[0, 1].legend()

order = np.argsort(coef)
ax[1, 0].barh(np.array(FEATURES)[order], coef[order],
              color=["tab:green" if c < 0 else "tab:red" for c in coef[order]])
ax[1, 0].set(title="Global explanation: standardised coefficients",
             xlabel="log-odds of malicious per 1 std")

o = np.argsort(np.abs(contrib))
ax[1, 1].barh(np.array(FEATURES)[o], contrib[o],
              color=["tab:green" if c < 0 else "tab:red" for c in contrib[o]])
ax[1, 1].set(title=f"Local explanation: request #{idx}, trust {trust[idx]:.1f}",
             xlabel="contribution to log-odds vs. average request")

fig.tight_layout()
fig.savefig("result.png", dpi=120)
print("\nSaved result.png")
