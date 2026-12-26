# Is the apparent improvement tied to a few examples?

Two models predict delivery delays for the same orders. Order 17 was unusually difficult for both. If you compare their two error lists independently, that shared difficulty becomes a source of noise. If you compare the two errors on each order first, much of the common difficulty cancels.

Define `dᵢ = error_Bᵢ − error_Aᵢ`. A negative mean difference favors B when lower error is better. The average of these paired differences equals the difference of the two means when they cover the same rows. The pairing matters for uncertainty because the errors for one order can move together. A difficult order should enter or leave a resample for both models at once.

The nonparametric bootstrap treats the observed sample as an empirical population. Draw the same number of observations with replacement, compute the statistic again and repeat. The distribution of the resulting estimates reveals sensitivity to which observations appear. Its usefulness depends on whether the resampled units reasonably represent the independent sampling process you want to study.

## Construct one bootstrap sample

Three orders produce the following absolute errors in minutes. Record the difference before doing any resampling.

| Order | A | B | B minus A |
| --- | --- | --- | --- |
| 0 | 5 | 3 | −2 |
| 1 | 2 | 3 | 1 |
| 2 | 8 | 6 | −2 |

The original mean difference is −1 minute. A bootstrap draw of order indices `[0, 0, 2]` gives three differences of −2 and a mean of −2. Another draw `[1, 1, 0]` gives a mean of zero. Repetition is essential. A shuffle without replacement would always include the same three values and return exactly the original mean.

A percentile interval uses quantiles of the bootstrap estimates. For a nominal 95 percent interval, the usual endpoints are the 2.5th and 97.5th percentiles. With three data points, the distribution is coarse and any numerical interval deserves considerable caution. Thousands of resamples cannot create new independent orders.

### Quick check

For the same table, a draw produces indices 1, 2 and 1. What is its mean difference in minutes?

> Retrieve the signed difference for each occurrence, including both copies of order 1.

**0**. The differences are 1, −2 and 1. Their sum and mean are both zero even though B wins on two of the three distinct original orders.

## Interpret the sign and range printed by SciPy

The baseline arrays contain ten paired errors. Subtraction produces seven differences of −1, one −2, one zero and one +1. Their total is −8, giving a mean change of −0.8. The program bootstraps the single array `delta`. Each entry already contains both models’ contributions for its order.

The recorded percentile interval from 5,000 draws is roughly −1.2 to −0.3. Its endpoints lie below zero in this sample. That is evidence of an improvement under the sampling assumptions. It does not establish performance in a new city or after retraining with different random seeds. Inspect individual regressions too. The seventh observation has higher error under B.

## Enumerate every draw for a tiny dataset

With three observations and three ordered choices made with replacement, only 27 ordered draws exist. Enumerate them exactly and count how often the resampled mean is positive. This removes the randomness of a finite simulation.

```python
from itertools import product
import numpy as np

differences = np.array([-2., 1., -2.])
indices = np.array(list(product(range(3), repeat=3)))
means = differences[indices].mean(axis=1)
print(np.unique(means, return_counts=True))
assert len(means) == 27 and (means > 0).sum() == 1
assert (means == 0).sum() == 6
np.testing.assert_allclose(means.mean(), differences.mean())
```

The four possible means are −2, −1, 0 and 1 with counts 8, 12, 6 and 1. A positive average requires selecting the only unfavorable order three times. These counts describe resampling from this empirical distribution. They are not a posterior probability that one model is better.

## Identify the independent unit

Your evaluation table contains 3,000 frames from just ten video clips. Consecutive frames are highly similar. The target is average performance for a new clip, with each clip equally important. Explain how to adapt the paired bootstrap and what uncertainty remains.

> Give each clip one paired statistic before drawing replacements. Decide whether a longer clip should contribute extra weight.

### Worked solution

Compute the mean B-minus-A frame error within each clip. Draw ten clip IDs with replacement and average the ten corresponding clip means. Repeat to form a distribution over equal-weight clip performance. If multiple clips come from one shared recording or subject, an even larger grouping might be needed. With only ten independent clips, interval endpoints can be sensitive to individual clips. Collect more independent clips and show the per-clip differences along with the interval.
