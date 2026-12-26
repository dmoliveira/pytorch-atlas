# Can a classifier be right just as often and become more trustworthy?

A classifier marks a group of requests with probabilities near 0.9. Only seven in ten turn out positive. The model may rank the examples well yet overstate its confidence. Calibration asks whether events assigned a given probability occur at approximately that rate over comparable cases.

For binary classification a logit `z` corresponds to probability `1 / (1 + exp(−z))`. Temperature scaling replaces z by `z / T` with `T > 0`. A temperature greater than one pulls probabilities toward one half. A temperature below one pushes them toward the extremes. The ordering of logits and the side of zero on which each lies stay fixed.

Fit the temperature on held-out labeled examples after training the original model. Minimize a probability-sensitive objective such as negative log likelihood. Keep a final evaluation set separate. A one-parameter adjustment has limited flexibility. It can moderate a scale error while leaving more complex group-specific distortions unresolved.

## Inspect a table of odds

Use logits that are logarithms of simple odds. A score of `log(9)` gives odds of nine to one and probability 0.9. Dividing that logit by two takes the square root of the odds, producing three to one and probability 0.75.

| Raw logit | Probability at T = 1 | Probability at T = 2 | Above 0.5 |
| --- | --- | --- | --- |
| −log 9 | 0.10 | 0.25 | No |
| log 4 | 0.80 | 0.667 | Yes |
| log 9 | 0.90 | 0.75 | Yes |
| log 81 | 0.988 | 0.90 | Yes |

A decision rule that sends only probabilities of at least 0.8 for review would accept three examples in the first probability column and one in the second. The ordinary 0.5 classifier remains unchanged. This distinction matters when the probability controls a cost-sensitive decision or a follow-up queue.

### Quick check

A raw logit is `log(16)`. What probability results after scaling with temperature two?

> The new odds are the square root of sixteen. Convert odds r to probability using r divided by one plus r.

**0.8**. The new odds are four to one. This example lies exactly on a 0.8 threshold, so the equality convention matters.

## Recover the planted scale in the program

The generator draws latent logits and then samples binary outcomes using the sigmoid of those logits. The reported raw scores are deliberately multiplied by three. In the population, dividing by three restores the probabilities that generated the labels. Finite calibration samples produce an estimate rather than an exact recovery.

The objective uses `logaddexp(0, z) − yz`. This is the binary negative log likelihood written in a form that avoids explicitly computing the logarithm of tiny probabilities. The bounded optimizer sees only the first 2,000 rows. The last 2,000 rows evaluate its result. The recorded fit is around 3.134, with test loss falling from 0.668 to 0.479 and accuracy remaining 0.771.

The equality assertion tests the 0.5 decisions against the original logit signs. It does not establish that every subgroup has become calibrated. Plot event frequency against mean predicted probability in groups with enough observations to interpret the result.

## Find a calibration error that temperature cannot fix

Construct a model that gives every example logit zero while the observed positive rate is 0.8. Sweep several temperatures. Compare with adding an intercept chosen from the known odds for this toy example.

```python
import numpy as np
from scipy.special import expit

y = np.array([1., 1., 1., 1., 0.])
z = np.zeros_like(y)
temps = np.array([.2, 1., 3., 10.])
scaled = expit(z[None, :] / temps[:, None])
shifted = expit(z + np.log(4))
print(scaled.mean(axis=1), shifted.mean())
np.testing.assert_allclose(scaled, .5)
np.testing.assert_allclose(shifted, .8)
assert ((shifted - y)**2).mean() < ((scaled[0] - y)**2).mean()
```

Dividing zero by a positive number always returns zero. The intercept changes the base probability, which temperature alone cannot do. Neither transformation distinguishes individual examples in this constant-score dataset. Estimate an intercept on calibration data and test its value elsewhere before using it in a real service.

## Preserve a legacy operating point

A reviewer wants to keep exactly the same selected examples after a fitted temperature of two. The old probability threshold was 0.9. Compute the corresponding new threshold. Explain when preserving the original set of decisions would defeat the purpose of calibration.

> Convert the old threshold to log odds, divide by the temperature and convert back.

### Worked solution

The old logit threshold was `log(9)`. Dividing it by two gives `log(3)`, so the equivalent probability threshold is 0.75. Matching the inequality and tie convention preserves the selected set. This can be useful for a queue with a fixed review budget. If the threshold encodes expected costs using genuine probabilities, preserving old errors may be undesirable. Re-evaluate the cost rule using the newly calibrated probabilities and a fresh sample.
