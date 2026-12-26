"""Derive an exact denoiser for two points

Suppose the clean signal is equally likely to be −1 or +1. We observe y = a x + σ ε with standard Gaussian noise ε. The likelihood ratio gives posterior log odds 2ay / σ² in favor of +1. Converting those odds into a conditional mean gives tanh(ay / σ²).

Under squared loss the best deterministic estimate is this conditional mean. At y near zero the two origins are hard to distinguish, so the estimate lies between the possible clean values. A posterior draw, a most likely class and a mean answer three different questions. Use this tiny distribution to test a denoiser exactly.

What should the estimate be at y = 0, and is that estimate a possible clean sample?

The conditional mean is zero. Each origin has probability one half. A clean draw can only be −1 or +1, so the mean is not a possible clean draw.

Keep a fixed, double the noise standard deviation and find the new posterior log odds for y = 1.

Doubling the standard deviation multiplies variance by four. The log odds shrink to one quarter of the original value. With a = 0.8 and σ changing from 0.6 to 1.2 the new log odds are about 1.11.

Why can the best squared-error estimate be zero?|The posterior can place equal mass on −1 and +1|The clean dataset includes zero|Noise can never change a sign

A mean can lie between support points. Zero balances the expected squared errors of two equally likely values.

Luo · Understanding Diffusion Models, A Unified Perspective (2022)|https://arxiv.org/abs/2208.11970
"""

import numpy as np
from scipy.special import softmax
from scipy.stats import norm

a, sigma = 0.8, 0.6
clean = np.array([-1.0, 1.0])
y = np.array([-1.0, -0.25, 0.0, 0.25, 1.0])
log_density = norm.logpdf(y[:, None], loc=a * clean, scale=sigma)
probability = softmax(log_density, axis=1)
estimate = probability @ clean
closed = np.tanh(a * y / sigma**2)
np.testing.assert_allclose(estimate, closed, atol=1e-12)
print("observations", y)
print("P(positive)", probability[:, 1].round(3))
print("posterior mean", estimate.round(3))
print("estimated noise", ((y - a * estimate) / sigma).round(3))
