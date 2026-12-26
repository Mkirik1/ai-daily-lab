# Day 029: Zero-trust style trust score

**Question:** can a plain logistic model give every access request a trust score *and* a per-request explanation, without losing accuracy to a black-box model?

**Data:** 20,000 synthetic access-log events (~4% attacks) with 8 signals: new device, log geo distance, off-hours, failed logins in 24 h, MFA passed, privileged target, anonymising network, request rate. 70/30 stratified split. Trust = 100 × (1 − P(attack)).

| Model | ROC-AUC | PR-AUC | Fit + predict |
|---|---|---|---|
| **Logistic (explainable)** | **0.994** | **0.953** | 0.02 s |
| Gradient boosting (300 iters) | 0.992 | 0.944 | 0.31 s |

Policy on the logistic trust score (test set):

| Action | Trust | Share of requests | Share of attacks | Share of benign |
|---|---|---|---|---|
| Allow | ≥ 90 | 94.8% | 6.4% | 98.7% |
| Step-up MFA | 50–90 | 1.3% | 6.0% | 1.1% |
| Deny | < 50 | 3.9% | 87.6% | 0.2% |

Strongest signals (log-odds per 1 std): geo distance +2.22, failed logins +1.81, MFA passed −0.96, request rate +0.95.
A borderline attack (trust 70.4, sent to step-up) is explained by: geo distance +2.55, new device +2.35, no MFA +2.11, failed logins +1.30.

![result](result.png)

**Takeaway:** when risk signals add up roughly independently, the logistic model matches gradient boosting (it is even slightly ahead here) and its coefficients give a free, exact "why" for every decision.
The policy denies 87.6% of attacks while bothering only 1.3% of benign users; the 6.4% of attacks that get through look benign on every signal, which is a data problem, not a model one.

Run: `python main.py`
