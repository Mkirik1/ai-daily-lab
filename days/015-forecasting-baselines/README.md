# Day 015: Time-series forecasting baselines

**Question:** on an hourly sensor-like series, how much does a simple linear model on lag features beat the naive baselines every forecast should be compared against?

**Data:** synthetic hourly series, 120 days (2,880 points): linear trend + daily cycle (two harmonics) + weekend offset + AR(1) noise (φ = 0.7). Every method forecasts 24 h ahead from 54 rolling origins over the last 30 days (one every 13 h, so all hours of the day are covered). The linear model is ridge regression on the last 48 values (relative to the latest one) + hour-of-day one-hot, one direct output per horizon step, trained only on data before the test window.

| Method | MAE | RMSE | MAE at 1 h | MAE at 24 h |
|---|---|---|---|---|
| Naive (last value) | 4.505 | 5.454 | 1.467 | 1.832 |
| Seasonal naive (same hour yesterday) | 1.726 | 2.156 | 1.796 | 1.832 |
| Moving average (24 h) | 3.486 | 4.130 | 3.159 | 3.323 |
| **Linear (48 lags)** | **1.323** | **1.681** | **0.834** | **1.559** |

![result](result.png)

**Takeaway:** seasonal naive is the baseline to beat — it cuts naive MAE by 62% for free. The lag-based linear model beats it at every horizon (−23% MAE overall, −54% at 1 h) because it uses both the recent level (short-term AR noise) and the daily shape.

Run: `python main.py`
