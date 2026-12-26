# Can a walker discover the shortest route without a map?

Consider five squares numbered zero through four. A walker can go left or right. Trying to move left from zero keeps it in place. Arriving at four gives one reward and ends the episode. We can work out the best route by inspection, which makes this an excellent place to test an algorithm that sees only the transitions it experiences.

An action value `Q(s, a)` estimates the return from taking action `a` in state `s` and then acting optimally. After each transition the learner constructs a target from the observed reward plus the discounted best estimate at the next square. On a terminal transition only the reward remains. The difference between target and current estimate is the temporal-difference error.

Q-learning moves the selected table entry a fraction `α` of the way toward that target. The behavior policy can try exploratory actions even though the target assumes a greedy continuation. This separation is why Q-learning is called off-policy. Coverage still matters. A value for an action we never try receives no direct correction.

## Work backward through the first few visits

Start with zeros, use a learning rate of 0.3 and discount 0.9. Suppose the walker first reaches the goal by moving right four times. When it crossed from two to three the estimate at three was still zero. Follow the next updates on a second pass.

| Episode | Transition | Previous Q | Target | New Q |
| --- | --- | --- | --- | --- |
| 1 | 2 → 3 | 0 | 0 | 0 |
| 1 | 3 → 4 | 0 | 1 | 0.30 |
| 2 | 2 → 3 | 0 | 0.9 × 0.30 | 0.081 |
| 2 | 3 → 4 | 0.30 | 1 | 0.51 |

The second visit to square two uses the old 0.30 at square three. The new estimate 0.51 will matter on a later visit. This timing explains why a sequence of successful episodes can precede any positive score for the earliest transition.

### Quick check

A transition has reward zero and reaches a nonterminal state whose best value is 0.8. If the current entry is 0.4, the discount is 0.9 and the learning rate is 0.25, what is the updated entry?

> Compute the target first. Add only one quarter of its difference from the old entry.

**0.48**. The target is 0.72, the error is 0.32 and the increment is 0.08.

## Follow one step from policy to update

The table has five rows and two action columns. The random choice among `best` shares ties between left and right. That matters early because every action initially has the same value. With probability 0.2 the program samples from both actions regardless of their estimates.

For action zero, `2 * a - 1` evaluates to negative one. Action one yields positive one. The lower clamp implements the left boundary. The terminal branch sets a fixed target of one, while every other transition in this environment has zero immediate reward.

The final rightward values follow `[0.9³, 0.9², 0.9, 1]`. Compare the two leftward entries at zero and one. Both actions lead to zero, so both approach `0.9 × 0.729 = 0.6561`. This is a more precise diagnostic than checking the greedy directions alone.

## Replay one successful trip in opposite orders

Can we get more information out of the same four recorded transitions? Set the learning rate to one for a deterministic backup. Sweep over the experience once in each direction.

```python
import numpy as np

def sweep(order):
    q = np.zeros((5, 2))
    for s in order:
        nxt = s + 1
        q[s, 1] = 1. if nxt == 4 else 0.9 * q[nxt].max()
    return q[:4, 1]

forward = sweep(range(4))
reverse = sweep(reversed(range(4)))
print(forward, reverse)
np.testing.assert_allclose(forward, [0, 0, 0, 1])
np.testing.assert_allclose(reverse, [0.729, 0.81, 0.9, 1])
```

Reverse order makes each new estimate available immediately to its predecessor. This example has a single deterministic chain of successful actions. In a stochastic environment a single reward realization can mislead the learner, and an aggressive learning rate can erase useful evidence from previous visits.

## Distinguish a time limit from a real ending

A data collector stops after forty moves even when the walker is still on square two. The last transition pays zero and leads to a state with best value 0.8. Should its target be zero or 0.72? Explain two task definitions that lead to different answers.

> Decide whether the task itself ends at forty moves or the collector simply stopped observing it.

### Worked solution

For the continuing corridor task the cutoff truncates observation. Bootstrap from the actual final observation to get `0.9 × 0.8 = 0.72` before resetting the simulator. For a task defined to end after exactly forty moves the remaining return is zero. In that case include remaining time in the state, since the value of a square can depend on the number of moves left.
