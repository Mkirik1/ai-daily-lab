# Day 010: Anomaly detection with Isolation Forest on IIoT sensor data

**Question:** can an unsupervised Isolation Forest catch different machine faults (spikes, slow drift, a stuck sensor) better than a simple z-score threshold?

**Data:** synthetic machine with 3 sensors (temperature, vibration, current), 1 sample/minute for 7 days (10,080 rows) with a shared daily load cycle. Injected faults: 25 vibration spikes, a 10-hour overheating drift and a 6.7-hour stuck vibration sensor (9.1% of samples labelled anomalous). Labels are used only for scoring.

| Method | ROC AUC | Precision | Recall | F1 | Recall spike / drift / stuck |
|---|---|---|---|---|---|
| Z-score, \|z\| > 3 (raw) | 0.717 | 1.000 | 0.088 | 0.162 | 0.81 / 0.05 / 0.00 |
| Isolation Forest (raw values) | 0.889 | **0.596** | **0.596** | **0.596** | 1.00 / **0.95** / 0.12 |
| Isolation Forest (raw + 30-min window features) | **0.931** | 0.571 | 0.571 | 0.571 | 0.99 / 0.54 / **0.53** |

Both forests use 300 trees and contamination = true anomaly share; each fits in about 0.5 s on CPU.

![result](result.png)

**Takeaway:** Isolation Forest beats the z-score rule by a wide margin, but each fault needs the right view: raw values catch spikes and drift, while a stuck sensor is invisible until you add window features like log-std (0.12 → 0.53 recall).
Adding window features gives the best overall ranking (AUC 0.931) at the cost of some drift recall, so in practice it is worth running both detectors.

Run: `python main.py`
