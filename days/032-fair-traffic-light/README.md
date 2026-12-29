# Day 032: Fairness in RL — a waiting-time reward on a toy traffic light

**Question:** a traffic-light agent rewarded only for short queues can make the quiet side street wait a long time. Does adding a penalty on the longest head-of-line wait make it fairer, and how much efficiency does that cost?

**Data:** a simulated two-phase intersection. A busy North–South road (Poisson arrivals, 0.50 cars/step) and a quiet East–West street (0.12 cars/step); the green approach serves 1 car/step and every switch costs one all-red step. Tabular Q-learning (α = 0.1, γ = 0.95, ε decays to 0.02) on binned queue lengths, binned head-of-line waits and the phase, 400 episodes × 1,000 steps, 5 seeds. Two rewards: *queue* = −(total queue) and *fair* = −(total queue) − (max head-of-line wait / 10)². Each policy is evaluated on 20,000 fresh steps per seed; cars still waiting at the end count with their wait so far.

| Policy | Mean wait | p95 wait | Worst wait NS | Worst wait EW | Mean wait EW | Throughput |
|---|---|---|---|---|---|---|
| Fixed-time 20/8 | 5.8 | 17.0 | 25 | 31 | 9.8 | 0.620 |
| Longest queue first | 3.1 | 10.0 | 19 | 63 | 7.1 | 0.620 |
| Q-learning, queue reward | 2.2 | 6.0 | 15 | 38 | 3.7 | 0.620 |
| Q-learning, fair reward | 2.3 | 7.0 | 16 | 28 | 3.4 | 0.620 |

Waits are in simulation steps, worst waits are averaged over the 5 seeds. Training takes about 4 s per seed.

![result](result.png)

**Takeaway:** the fairness term cuts the side street's worst wait from 38 to 28 steps (−26%) while the mean wait rises only from 2.2 to 2.3, so most of the fairness comes almost for free. The greedy longest-queue rule is the least fair here: it leaves a small EW queue waiting up to 63 steps.

Run: `python main.py`
