# How can a reward at the exit guide a decision four moves away?

A robot moves on a small grid with a blocked central square. Entering the exit ends the episode and pays one unit. All other moves pay zero. If the robot values earlier rewards more, the best action may be found without enumerating every possible path.

Define the value of a state as the best discounted sum of future rewards obtainable from there. For a discount `γ` between zero and one, a reward received on the first move has weight one. A reward on the next move has weight `γ`. Each additional delay contributes another factor. The exit itself has no remaining value because the final payment has already been made on entry.

In a deterministic world each action specifies a next state. The Bellman optimality update tries each legal action, adds the immediate reward to the discounted value of its successor and keeps the maximum. This reuses the solution of a shorter problem. Starting from zeros and updating every square together gives successive estimates based on longer planning horizons.

## Send one payment across four edges

Number the cells from zero to eight in row-major order. Cell four is blocked and cell eight is the exit. A shortest route from zero is `0 → 1 → 2 → 5 → 8`. Work from the end to see when the gain becomes visible at the start.

| Sweep | Newly informed cells | Best remaining distance | Value for γ = 0.9 |
| --- | --- | --- | --- |
| 1 | 5, 7 | 1 move | 1 |
| 2 | 2, 6 | 2 moves | 0.9 |
| 3 | 1, 3 | 3 moves | 0.81 |
| 4 | 0 | 4 moves | 0.729 |

The fourth move pays one, and three earlier steps discount that payment. The resulting start value is `0.9³`. There are two equally good first moves. A greedy implementation that always prefers the first one can conceal a tie between optimal paths.

### Quick check

Another grid requires five moves to reach its only exit. At discount 0.5 and with a one-unit payment on entry, what is the start value?

> The first move carries exponent zero. Count how many moves occur before the payment.

**0.0625**. Four discounts give `(1/2)⁴ = 1/16`. A fifth factor would delay the reward by one extra transition.

## Inspect the state enumeration and the timing

In `neighbors`, `divmod(i, 3)` converts a flat index into a row and column. Testing each coordinate rules out moves that wrap around an edge of the flattened array. The center is excluded from possible successors. Both the wall and the finished state keep their original zero entries.

The separate arrays `new` and `value` make the update synchronous. Each candidate reads only the previous sweep. Overwriting `value` in place could carry a new result through several cells during one traversal, making the reported timing depend on iteration order.

The number of changed cells is two, two, two, one and finally zero. On this grid a longer detour cannot beat a shorter path because the only positive payment occurs at the exit. In a stochastic environment the maximum must compare expected action returns, which requires averaging over the possible successors of each action first.

## Find the discount at which a detour wins

Offer the robot two options. The nearby exit pays three immediately. A distant exit pays five on the third move. Compare the two returns for a range of discounts, then compute the exact switch point.

```python
from math import isclose, sqrt

threshold = sqrt(3 / 5)
for discount in (0.5, 0.75, 0.8, 0.95):
    near, far = 3., 5 * discount**2
    print(discount, near, round(far, 3), "far" if far > near else "near")
    assert (far > near) == (discount > threshold)
assert isclose(5 * threshold**2, 3.)
```

The delayed payment is worth 2.8125 at 0.75 and 3.2 at 0.8. Equality occurs at about 0.7746. The same physical layout now produces different optimal actions as the discount changes. This is a useful reminder that the discount expresses a preference about timing in addition to helping iterative computation converge.

## Plan with an unreliable shortcut

The robot can take a guaranteed two-move route paying one on entry or try a shortcut. The shortcut succeeds immediately with probability 0.6. Failure pays zero and returns the robot to the starting state. At discount 0.9, should the robot keep attempting the shortcut or use the guaranteed route?

> For repeated attempts let `V` be the start value and write a one-step equation that includes the return after failure.

### Worked solution

Repeated attempts satisfy `V = 0.6 + 0.4 × 0.9 V`. Solving gives `V = 0.6 / 0.64 = 0.9375`, which exceeds the guaranteed route’s 0.9. The Bellman maximum therefore selects the shortcut here. With a hard limit on moves, the remaining time would need to enter the state because the value of another attempt depends on how many chances are left.
