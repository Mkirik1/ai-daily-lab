# Day 031: Q-learning on a grid world

**Question:** can tabular Q-learning find the optimal route through a slippery grid with lava, and how does it compare with on-policy SARSA and the exact optimum?

**Data:** a generated 8×8 grid world with walls, two lava strips (−50, episode ends) and a goal (+10). Each step costs −1, and 10% of moves go in a random direction. γ = 0.97, α = 0.2, ε decays from 1.0 to 0.05 over the first 60% of 3,000 episodes, 5 seeds. Value iteration on the known model gives the reference optimum. Each greedy policy is scored on 2,000 noisy rollouts.

| Policy | Mean return | Reaches goal | Falls in lava | Optimal action in free cells | Train time / seed |
|---|---|---|---|---|---|
| Value iteration (exact) | −4.70 | 99.8% | 0.2% | 100% | – |
| Q-learning | −4.87 | 99.9% | 0.1% | 80.0% | 0.52 s |
| SARSA | −4.78 | 99.9% | 0.1% | 80.0% | 0.57 s |

![result](result.png)

**Takeaway:** both learners reach the optimum's return (within 0.2) after about 500 episodes and take the same 14-step route. The other 20% of cells, where the greedy action is not optimal, sit in corners the agent rarely visits, so they don't change the return. SARSA's learning curve dips more while ε is still high because it learns the value of the exploring policy. Q-learning learns the greedy one.

Run: `python main.py`
