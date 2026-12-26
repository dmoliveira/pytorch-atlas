# Why would the best denoiser return a value that never occurs?

A clean signal takes values −1 and +1 with equal probability. We observe `y = a x + σ ε` where `ε` is standard Gaussian noise, `a` is the signal amplitude and `σ` the noise standard deviation. A measurement near zero is compatible with either source. Which value should a denoiser report?

That depends on what we score. A classifier can choose the more probable sign. An estimator minimizing expected squared error should report the conditional mean. A sampler should reproduce the whole conditional distribution over signs. These procedures agree when one possibility is almost certain and give very different answers when the evidence is ambiguous.

The two-point problem has an exact posterior, the distribution of the clean signal after seeing a measurement. It gives us a reference for testing what a learned denoiser approximates. It also explains why a single squared-error prediction can land between convincing alternatives.

## Compute the evidence for each sign

The positive and negative hypotheses have Gaussian means `a` and `−a` with the same variance. In their log likelihood ratio the common constants cancel. The remaining difference is `((y + a)² − (y − a)²) / (2σ²) = 2ay / σ²`. Equal priors contribute zero log odds.

| Observation y | Log odds at a = 0.8 and σ = 0.6 | Probability of +1 | Posterior mean |
| --- | --- | --- | --- |
| −0.25 | −1.111 | 0.248 | −0.505 |
| 0 | 0 | 0.500 | 0 |
| 0.25 | 1.111 | 0.752 | 0.505 |

Apply the sigmoid to the log odds to get probability `p`. Averaging the two signs gives `p − (1 − p) = 2p − 1`, equivalently `tanh(ay / σ²)`. At zero, reporting zero incurs squared error one for either sign. Always returning +1 incurs zero half the time and four the other half, an expected error of two.

### Quick check

A different observation gives posterior probability 0.85 for +1 and 0.15 for −1. What is the squared-error-optimal estimate?

> Weight each possible clean value by its probability and add the results.

**0.7**. The positive contribution is 0.85 and the negative one is −0.15. A sign classifier would choose +1.

## Match the array calculation to Bayes’ rule

The vector `clean` holds two hypotheses. The singleton dimension in `y[:, None]` broadcasts five observations against their two possible Gaussian means. Each row of `log_density` contains two log likelihoods. A softmax over axis one normalizes the competing hypotheses for that observation. An equal prior multiplies both likelihoods by the same constant, which cancels.

Matrix multiplication by `clean` forms the conditional expectation. The assertion checks its agreement with the hyperbolic tangent formula. The final line uses the observation equation to infer the conditional mean of the noise, `(y − a E[x given y]) / σ`.

At observation 0.25 the estimated noise is roughly −0.256. A positive observation can have a negative estimated disturbance because the predicted clean contribution, about 0.404, is larger than the measurement. This signed residual becomes important when moving between noise prediction and clean prediction in diffusion models.

## Give one source a higher prior probability

Suppose +1 occurs three times as often as −1. A zero observation now has equal likelihood under both hypotheses but different prior weights. Locate the new measurement where the hypotheses tie.

```python
import numpy as np
from scipy.special import softmax

a, sigma = 0.8, 0.6
signs = np.array([-1., 1.])
prior = np.array([0.25, 0.75])
boundary = -sigma**2 * np.log(3) / (2 * a)
obs = np.array([boundary, 0.])
loglik = -(obs[:, None] - a * signs)**2 / (2 * sigma**2)
posterior = softmax(loglik + np.log(prior), axis=1)
print(boundary, posterior @ signs)
np.testing.assert_allclose(posterior[0], [0.5, 0.5])
np.testing.assert_allclose(posterior[1], prior)
```

The new tie occurs near −0.247. Negative evidence is required to offset the more common positive sign. At zero the posterior mean is 0.5. A denoiser trained on a balanced population would miss this shift if deployed unchanged on the new mixture.

## Measure uncertainty left after denoising

For a measurement with posterior mean 0.6, find the smallest possible conditional mean squared error and the error from always choosing +1. What should a downstream application receive if it needs to represent uncertainty?

> The square of either sign is one. Use the second moment to compute the variance.

### Worked solution

The irreducible conditional error is the variance, `1 − 0.6² = 0.64`. The positive probability is 0.8. Predicting +1 therefore incurs `0.2 × 4 = 0.8`. The difference of 0.16 is the squared distance from +1 to the conditional mean. Supply both probabilities or posterior samples when later decisions depend on the alternatives. Returning a single mean alone hides the two possible clean outcomes.
