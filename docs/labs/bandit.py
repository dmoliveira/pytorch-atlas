"""How expensive is exploration?

A packet scheduler chooses among three routes with unknown success rates. Each round reveals only the chosen route’s binary outcome. A greedy policy exploits its best running estimate. An epsilon-greedy policy sometimes explores uniformly, even when another route currently looks better.

Generate a shared table of potential outcomes for paired trials. Every policy sees the same opportunities but only reads the entries it selects. Pull each route once, then compare cumulative pseudo-regret. This is the sum of gaps between the best true mean and each selected mean, not a sum of observed failures.

For true means 0.4, 0.55 and 0.7, what is the one-step pseudo-regret of choosing the first route if it succeeds?

The gap is 0.7 − 0.4 = 0.3, even after a success. Pseudo-regret compares expected rewards under the chosen and best actions.

Raise exploration to one after the three warm-up pulls. Compute expected cumulative pseudo-regret over 300 rounds.

Each uniform pull costs 0.15 on average. The three warm-up pulls cost 0.45 in total, so expected regret is 0.45 + 297 × 0.15 = 45. The realized selection sequence will fluctuate.

Why average across many trials?|Early random outcomes can lock a greedy policy onto a poor route|The best true route changes every round|Exploration always wins after one trial

A lucky first success may keep a weaker arm in use. Paired opportunities and repeated trials help separate this variation from differences between policies.

Sutton & Barto · Reinforcement Learning, An Introduction (2nd ed., 2018)|https://www.stat.cmu.edu/~brian/peem/brainstorming%20talk%20I%20gave%20in%20networkshop/Reinforcement%20Learning/RLbook2018.pdf
"""

import numpy as np

means = np.array([0.4, 0.55, 0.7])
trials, rounds = 300, 300
rng = np.random.default_rng(4)
outcomes = rng.random((rounds, trials, 3)) < means
random_arm = rng.integers(3, size=(rounds, trials))
coin = rng.random((rounds, trials))
rows = np.arange(trials)
for eps in (0.0, 0.1, 1.0):
    estimate = np.zeros((trials, 3))
    counts = np.zeros_like(estimate)
    regret = np.zeros(trials)
    for t in range(rounds):
        action = (
            np.full(trials, t)
            if t < 3
            else np.where(coin[t] < eps, random_arm[t], estimate.argmax(1))
        )
        reward = outcomes[t, rows, action]
        counts[rows, action] += 1
        estimate[rows, action] += (reward - estimate[rows, action]) / counts[
            rows, action
        ]
        regret += means.max() - means[action]
    print(
        f"epsilon {eps:.1f}   mean regret {regret.mean():.2f}   standard error {regret.std(ddof=1) / trials**0.5:.2f}"
    )
    assert np.all(counts.sum(1) == rounds)
