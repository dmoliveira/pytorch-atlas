"""Jump directly to a noisy timestep

At each step of a forward diffusion process multiply the signal by the square root of alpha and add independent Gaussian noise with variance 1 − alpha. A long sequence of such steps can be collapsed into one draw using the cumulative product of the alphas.

For a fixed clean value x₀, the noisy variable has mean √ᾱ x₀ and variance 1 − ᾱ. Compare a step-by-step simulation and a direct sample against these quantities. Their individual draws need not match. Their conditional distributions do, which is what makes sampling arbitrary training timesteps efficient.

If the cumulative retention ᾱ is 0.25 and x₀ is 2, what mean and variance should the noisy observations have?

The mean is √0.25 × 2 = 1. The conditional variance is 1 − 0.25 = 0.75. In the program the schedule determines a different retention.

Set every step’s retention to one. What changes about the distribution? What would happen at a step with retention zero?

All ones preserve the clean value exactly. A zero step replaces it with independent standard Gaussian noise, and the cumulative product stays zero afterward. The original value cannot be recovered from that sample alone.

Which coefficient multiplies the clean signal in a direct noisy draw?|Square root of cumulative retention|Cumulative noise variance|Sum of per-step retentions

Each step multiplies the previous signal by a square root. The product of those factors is the square root of their product.

Ho, Jain & Abbeel · Denoising Diffusion Probabilistic Models (2020)|https://arxiv.org/abs/2006.11239
"""

import numpy as np

rng = np.random.default_rng(6)
n = 50000
retention = np.linspace(0.995, 0.88, 20)
x = np.full(n, 2.0)
for a in retention:
    x = np.sqrt(a) * x + np.sqrt(1 - a) * rng.normal(size=n)
bar = retention.prod()
mean, variance = 2 * np.sqrt(bar), 1 - bar
direct = mean + np.sqrt(variance) * rng.normal(size=n)
print(f"theory   mean {mean:.3f}   variance {variance:.3f}")
for name, sample in [("chain", x), ("direct", direct)]:
    print(f"{name:6}   mean {sample.mean():.3f}   variance {sample.var():.3f}")
    np.testing.assert_allclose(
        [sample.mean(), sample.var()], [mean, variance], atol=0.025
    )
