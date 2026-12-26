"""Learn the corridor from experience

Now hide the transition table. A walker on squares zero through four can go left or right. A move into square four pays one and terminates the episode. Store a separate value for each state and action. Update only the entry touched by the latest transition.

During exploration the walker sometimes moves randomly. The learning target still uses the maximum estimated value at the next state. This makes Q-learning off-policy. Check the resulting greedy route against the shortest path and compare its start value with the analytic discounted reward.

A walker at square three goes right. Should the target include a discounted estimate of a next action?

No. Entering square four ends the episode. The target is exactly the immediate reward of one.

Start every episode at square three. What happens to coverage of earlier states as exploration decreases?

After learning the last step, a greedy walker immediately terminates. Reaching earlier states requires exploratory left moves. Without enough visits their action values can remain inaccurate even though the policy at the starting square succeeds.

What does the learning rate control?|The fraction of the temporal-difference error applied|The goal location|The number of possible actions

The update adds the learning rate times target minus current estimate. A small rate retains more of the old estimate.

Watkins & Dayan · Q-learning (1992)|https://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf
"""

import numpy as np

rng = np.random.default_rng(5)
q = np.zeros((5, 2))
gamma = 0.9
for _ in range(500):
    s = 0
    for _ in range(40):
        best = np.flatnonzero(q[s] == q[s].max())
        a = rng.integers(2) if rng.random() < 0.2 else rng.choice(best)
        nxt = max(0, s + 2 * a - 1)
        done = nxt == 4
        target = 1.0 if done else gamma * q[nxt].max()
        q[s, a] += 0.3 * (target - q[s, a])
        if done:
            break
        s = nxt
print("left and right values", q[:4].round(3))
print("greedy moves", q[:4].argmax(1))
np.testing.assert_allclose(q[:4, 1], gamma ** np.arange(3, -1, -1), atol=1e-4)
