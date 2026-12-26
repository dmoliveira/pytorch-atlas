# Why would a learner make its last mistakes worth half the next round?

An inspector can ask only one threshold question at a time. No single question classifies every package correctly, but several questions might complement each other. AdaBoost builds a weighted vote sequentially. After each round it changes the importance of the training examples so the next classifier faces a different problem.

Use labels and predictions in `{−1, +1}`. Their product is +1 on correct examples and −1 on mistakes. Let each example have a nonnegative weight and normalize all weights to sum to one. The weighted error `e` is the total weight of examples the current rule misses. It can differ from the raw fraction of mistakes after the first round.

For the binary exponential-loss version, a useful rule with `0 < e < 0.5` receives vote `α = 0.5 log((1 − e) / e)`. Multiply each sample weight by `exp(−α y h(x))` and renormalize. Correct examples receive a factor below one. Mistakes receive its reciprocal. The logarithm in the vote has a precise role in balancing the two groups.

## Derive the vote from a one-dimensional objective

Suppose a rule misses one fifth of the current weight. The total multiplier of the exponential loss for a proposed vote is `Z(α) = 0.8 exp(−α) + 0.2 exp(α)`. Differentiate and set the result to zero. This requires `0.8 exp(−α) = 0.2 exp(α)`, giving `exp(2α) = 4` and `α = log 2`.

| Group | Old mass | Multiplier | Before normalization | New mass |
| --- | --- | --- | --- | --- |
| Correct | 0.8 | 0.5 | 0.4 | 0.5 |
| Incorrect | 0.2 | 2 | 0.4 | 0.5 |

The normalization constant is 0.8. The exact minimizing vote equalizes the two unnormalized masses. Each previously missed example receives more weight, but the relative weights within the mistake group remain unchanged. Reusing the exact same classifier at this point would give it weighted error one half and no additional vote.

### Quick check

One missed example had weight 0.04 before this update. What is its normalized weight afterward?

> Multiply by two for a mistake and divide by the normalization constant 0.8.

**0.1**. Its share of the missed group stays one fifth. The group’s total weight rises from 0.2 to 0.5.

## Separate votes from training weights in the code

The lab initializes eight equal weights and a separate score vector of zeros. `sample_weight=weights` influences the stump selected by the tree algorithm. The Boolean array `missed` identifies errors, and summing their current weights gives the quantity used for the vote. Only the first iteration can safely assume that raw error frequency equals weighted error.

The score vector accumulates class predictions multiplied by their vote strengths. The sample weights are then adjusted for the next fit. In the first recorded round the error is 0.25, so the vote is about 0.549. The assertion checks that those mistakes now share half the mass. Later rounds can assign a large vote to a stump that fixes a small number of particularly influential mistakes.

## Weaken the vote deliberately

Some boosting procedures scale each contribution by a learning rate. Use half the optimal vote on the same error of one fifth. Compute how much mass remains on the previous mistakes after normalization.

```python
import numpy as np

error = .2
vote = .5 * np.log((1 - error) / error)
new_mass = []
for rate in (1., .5, 0.):
    wrong = error * np.exp(rate * vote)
    right = (1 - error) * np.exp(-rate * vote)
    new_mass.append(wrong / (wrong + right))
print(new_mass)
np.testing.assert_allclose(new_mass, [.5, 1/3, .2])
```

The half vote raises the error group to one third. With no vote, the distribution stays unchanged. The equal-mass assertion belongs to the full binary update. Preserving it after introducing a shrinkage factor would incorrectly flag the intended behavior as a bug.

## Investigate an example that never gets fixed

After several rounds, one mislabeled item holds a large share of the training weight. Explain how this could happen even when most training examples are easy. Propose an investigation and two possible responses that you would validate on held-out data.

> Track ratios of sample weights across rounds. Compare a consistently missed item with one that is always correct.

### Worked solution

For a positive vote α, the missed-to-correct weight ratio grows by `exp(2α)`. Repeating that pattern multiplies the effect across rounds. Inspect the highest-weight examples, original annotations and feature extraction for contradictions. Correct verified data errors under a documented policy. For legitimate difficult examples compare earlier stopping and smaller vote scales, measuring validation performance by subgroup. Removing every difficult point could erase the very cases the classifier needs to learn.
