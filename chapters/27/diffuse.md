# Can we train on the twentieth noise level without taking twenty steps?

Imagine making a noisy copy of a signal, then a noisy copy of the copy. Each step keeps some of the old signal and adds a fresh Gaussian disturbance. A diffusion model may train at many different levels of corruption. Simulating the full sequence for every training example would repeat a great deal of work.

Write one step as `xₜ = √αₜ xₜ₋₁ + √(1 − αₜ) εₜ`, where each noise draw is independent and standard normal. The squared coefficients sum to one. If the input already has mean zero and variance one and is independent of the new noise, this step preserves those two moments. For a fixed clean starting value the variance instead begins at zero and grows.

Let `ᾱₜ` denote the product of all retentions through time `t`. Given the starting value, the entire chain up to that time has the same marginal distribution as `√ᾱₜ x₀ + √(1 − ᾱₜ) ε`. This shortcut lets us choose a random time for each example and train on the resulting noisy observation in one operation.

## Collapse two independent disturbances

Start at `x₀ = 2`. Retain 0.81 on the first step and 0.64 on the second. Substituting the first expression into the second gives `x₂ = 0.8 × 0.9 × 2 + 0.8 √0.19 ε₁ + 0.6 ε₂`. The noise terms are independent, so their variances add.

| Stage | Cumulative retention | Conditional mean | Conditional variance |
| --- | --- | --- | --- |
| Start | 1 | 2 | 0 |
| First | 0.81 | 1.8 | 0.19 |
| Second | 0.5184 | 1.44 | 0.64 × 0.19 + 0.36 = 0.4816 |

The product of retentions is 0.5184 and the variance is exactly one minus that product. The same argument extends by induction. The next step rescales the old noise variance by its retention and adds the remaining fraction as fresh variance.

### Quick check

Apply a third step with retention 0.25 to the table. What is the new conditional mean?

> Multiply the previous mean by the square root of the new retention. The fresh noise has zero mean.

**0.72**. The signal amplitude halves, taking the mean from 1.44 to 0.72.

## Compare two distributions in the lab

The program starts 50,000 independent copies at the same scalar value. The sequence `np.linspace(0.995, 0.88, 20)` gradually increases the fraction of newly injected variance. Each iteration draws an independent noise vector covering every copy. The call to `retention.prod()` computes the cumulative factor used by the direct method.

Theory predicts a mean near 1.042 and variance near 0.729. The recorded chain gives 1.044 and 0.729, while independent direct samples give 1.040 and 0.731. The assertions check both statistics against theory with a sampling tolerance. Elementwise equality would fail because the two methods use different random draws.

For a training loss that consumes a single time at once, matching that conditional distribution suffices. For a movie of one evolving trajectory the joint distribution across times matters too. Drawing independent marginals can make adjacent frames jump in a way the original chain would never produce.

## Preserve a trajectory by combining the actual noise

Compute a single effective disturbance from the two noises already used in the chain. Predict whether this direct expression reproduces only the average or each individual sample.

```python
import numpy as np

rng = np.random.default_rng(9)
e1, e2 = rng.standard_normal((2, 12000))
x1 = 1.8 + np.sqrt(0.19) * e1
x2 = 0.8 * x1 + 0.6 * e2
effective = (0.8 * np.sqrt(0.19) * e1 + 0.6 * e2) / np.sqrt(0.4816)
direct = 1.44 + np.sqrt(0.4816) * effective
print(np.max(np.abs(x2 - direct)), np.cov(x1, x2)[0, 1])
np.testing.assert_allclose(x2, direct, atol=1e-12)
```

The maximum difference is at floating-point precision. The first noise appears in both observations, producing conditional covariance `0.8 × 0.19 = 0.152` in the population. An independent direct draw for the second observation would preserve its marginal variance and erase that covariance.

## Diagnose a variance calculation on a mixed dataset

A dataset contains equally many clean values of −2 and +2. A teammate expects noisy variance 0.75 at cumulative retention 0.25. Measurements over the whole dataset are much larger. Calculate the expected variance and identify what the teammate measured.

> Add the expected within-group variance to the variance of the two group means.

### Worked solution

Each group has conditional variance 0.75. The two conditional means are −1 and +1, giving between-group variance one. The total is 1.75 by the law of total variance. To check the corruption process alone, group observations by starting value or subtract the scaled clean signal before measuring residual variance.
