# How can a random sample carry a gradient?

A sensor predicts both the center of a measurement and how uncertain that measurement is. During training we draw a possible value from its predicted distribution and measure the downstream cost. A useful learning rule needs to tell us how that cost would change if we moved the center or widened the distribution.

For a Gaussian draw, write `z = μ + σ ε` where `ε` is a standard normal sample independent of the learned parameters. Imagine saving the random number on a slip of paper. We can now change the parameters while holding the slip fixed. The transformation from them to the sample is differentiable. Averaging these pathwise derivatives estimates the derivative of the expected cost under suitable smoothness and integrability conditions.

Predicting a log variance `v` keeps the raw parameter unconstrained. The variance is `exp(v)` and the standard deviation is `exp(v / 2)`. The factor of one half matters twice, first in the size of the draw and again in its derivative. Reparameterization lets ordinary automatic differentiation handle both.

## Differentiate a two-sample estimate

Choose `μ = 0.7`, `v = 0` and squared cost `z²`. For one fixed draw the derivative with respect to the mean is `2z`. The derivative with respect to the log variance is `2z × σε / 2 = zσε`. Take a symmetric pair of possible noise values.

| Noise ε | Sample z | Cost z² | Mean derivative | Log variance derivative |
| --- | --- | --- | --- | --- |
| −1 | −0.3 | 0.09 | −0.6 | 0.3 |
| +1 | 1.7 | 2.89 | 3.4 | 1.7 |
| Average | 0.7 | 1.49 | 1.4 | 1.0 |

This pair gets the exact population derivatives for a special reason. Expanding `(μ + σε)²` uses only the first two noise moments. The pair has mean zero and mean square one, matching the standard normal on both. A fourth-power cost would involve higher moments and break the coincidence.

### Quick check

Keep the same mean and set the log variance to `log 4`. For squared cost, what is the population derivative with respect to the log variance?

> Expand the expectation to get `μ² + exp(v)` and differentiate the second term.

**4**. The derivative is the variance itself. At this setting the standard deviation is two.

## Check the sampled gradient against an exact result

The lab creates two scalar leaves and a vector of 100,000 independent noise draws. Broadcasting applies the same parameters to every entry. Taking the mean before `torch.autograd.grad` gives the gradient of the Monte Carlo estimate directly. A sum would scale both reported derivatives by the sample count.

The recorded values of about 1.3896 and 0.9922 differ slightly from the analytic 1.4 and 1.0. The absolute tolerance accounts for sampling error at the fixed seed. A single successful comparison cannot establish that a new estimator is unbiased across many distributions.

The printed KL divergence of 0.245 measures the distance in expected log density from this Gaussian to the unit normal in the specified direction. Here their variances agree, so only half the squared difference in means remains. The printed KL is separate from the sampled squared-cost gradient.

## Cancel the noise in one derivative

Pair every draw with its negative. Predict which of the two estimated derivatives becomes exact for squared cost. Use deliberately uneven magnitudes so the empirical mean square differs from one.

```python
import torch

mu = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
v = torch.zeros_like(mu, requires_grad=True)
e = torch.tensor([0.1, -0.4, 1.8], dtype=mu.dtype)
paired = torch.cat([e, -e])
z = mu + (v / 2).exp() * paired
dm, dv = torch.autograd.grad(z.square().mean(), (mu, v))
print(dm.item(), dv.item())
torch.testing.assert_close(dm, 2 * mu)
torch.testing.assert_close(dv, e.square().mean())
assert not torch.isclose(dv, v.exp())
```

Pairing cancels every term linear in the noise, giving the exact mean derivative. The even term survives in the log variance derivative, which is about 1.137 here. This technique is called antithetic sampling. Its effect on a more complicated decoder depends on the shape of the cost.

## Debug a noisy numerical derivative

A student checks the derivative of a stochastic reconstruction loss using `(L(μ+h) − L(μ−h)) / (2h)`. Each evaluation draws fresh noise. The estimate gets less stable as `h` shrinks. Design a fairer comparison with autograd.

> Keep the noise tensor fixed for all evaluations of one finite-difference check.

### Worked solution

Generate a batch of noise once and pass it to the positive perturbation, negative perturbation and differentiable computation. All three now refer to the same sample-average function. Independent sampling would leave random differences divided by a vanishing denominator. Use double precision, try several step sizes to detect rounding error, then repeat with new batches to study sampling variability separately.
