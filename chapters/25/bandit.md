# Why would a good policy deliberately choose a worse route?

A service routes each job to one of three machines. The job either completes on time or misses its deadline. You observe the outcome only for the machine you chose. If one machine happens to fail on the first job, always choosing the current winner could leave a fast machine idle forever.

A multi-armed bandit models this tradeoff with one action per round and no persistent environmental state to control. Each arm has an unknown mean reward. Exploitation selects an arm with the largest estimate. Exploration obtains evidence that could change those estimates. An epsilon-greedy policy chooses a uniformly random action with probability `ε` and otherwise uses a greedy action.

A simulator gives us an advantage over a real routing system. We know each true mean, so we can charge the difference between the best available mean and the chosen arm’s mean. Cumulative pseudo-regret adds these gaps over time. It separates the quality of the decisions from the luck of the individual rewards, although random outcomes still shape future decisions.

## Score a short history with an unlucky winner

Suppose the means are 0.40, 0.55 and 0.70. Try each arm once, then choose the arm with the best sample mean. The following is a possible sequence of observations.

| Round | Chosen arm | Reward | Gap | Running pseudo-regret |
| --- | --- | --- | --- | --- |
| 1 | A | 0 | 0.30 | 0.30 |
| 2 | B | 1 | 0.15 | 0.45 |
| 3 | C | 0 | 0 | 0.45 |
| 4 | B | 0 | 0.15 | 0.60 |

After round four the estimates are `[0, 0.5, 0]`. A purely greedy policy will keep selecting B in this history. The earlier success keeps its finite-sample mean strictly above zero even through a long run of failures. Trying C again is the only way to collect better evidence about C.

### Quick check

Once the estimates correctly favor C, a policy explores uniformly on 20 percent of rounds. How much pseudo-regret does it incur in expectation over 100 rounds if the ranking stays fixed?

> A uniform draw has mean gap `(0.30 + 0.15 + 0) / 3`. Include the possibility of exploring the best arm.

**3**. Twenty expected exploratory draws at 0.15 each cost three expected successes. The remaining greedy choices have zero gap.

## Follow one simulated learner inside the arrays

The first dimension of `outcomes` is time and the second identifies independent trials. The third contains a potential outcome for each machine. The gather `outcomes[t, rows, action]` exposes just the chosen one to each learner. Reusing the same potential outcomes and random draws across epsilon settings pairs their trajectories for comparison.

Each count increases before the update. The expression `estimate += (reward − estimate) / count` is the running sample mean. It requires a separate count for each arm because they receive different numbers of observations. The first three forced pulls give all arms an initial measurement. Ties in `argmax` favor the first index.

Across the recorded trials, epsilon 0.1 incurs about 14.02 mean regret versus 25.06 for greedy play and 44.80 for uniform play. The reported standard error describes the precision of each estimated mean. A different horizon or a smaller gap can change which policy wins.

## Use the shared randomness to compare policies

Consider two fixed policies that always pick different routes. A common workload makes both routes more likely to succeed on easy jobs. Compare the uncertainty in the paired difference with the estimate obtained by discarding the pairing.

```python
import numpy as np

rng = np.random.default_rng(17)
difficulty = rng.random(2000)
fast = (difficulty < 0.70).astype(float)
slow = (difficulty < 0.55).astype(float)
delta = fast - slow
paired = delta.std(ddof=1) / np.sqrt(len(delta))
independent = np.sqrt((fast.var(ddof=1) + slow.var(ddof=1)) / len(delta))
print(delta.mean(), paired, independent)
assert paired < independent
assert np.array_equal(delta, (difficulty >= 0.55) & (difficulty < 0.70))
```

Only intermediate jobs contribute to the difference. Positive covariance cancels much of the variability when subtracting matched observations. For the adaptive strategies in the lab, store one final regret per trial per policy and compute differences at the trial level. Individual rounds within a learner depend on its history.

## Budget exploration under a long horizon

A deployment runs for 10,000 rounds after initialization. Assume the greedy choice stays optimal. With the same means, how large can a constant epsilon be if expected exploration cost must stay at or below 30? What would make that calculation optimistic?

> Multiply the horizon by the uniform mean gap and by the exploration probability.

### Worked solution

The expected cost is `10,000 × 0.15 × ε`, so `ε ≤ 0.02`. This bounds only the cost of uniform choices under the stated ranking. A wrong greedy estimate can incur additional regret for many rounds. A change in machine performance also invalidates the stationary gaps. Check several seeds, horizons and change points before committing to the schedule.
