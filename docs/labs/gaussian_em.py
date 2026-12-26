"""Give a point two possible homes

A measurement may belong to either of two overlapping populations. A Gaussian mixture assigns each point a responsibility for every component. These soft weights reflect distance, component spread and prior frequency. Normalize joint log densities with log-sum-exp to avoid multiplying tiny numbers.

Expectation maximization alternates between computing responsibilities and updating weighted means, variances and component masses. Track the observed-data log likelihood before each update. It should rise or stay level for exact EM, which can still find local optima. A small variance floor prevents a component from collapsing onto a single measurement.

If both Gaussians have equal variance and equal prior mass, how much responsibility does each take for a point exactly halfway between their means?

Each receives one half. Equal distances, variances and prior masses produce identical unnormalized likelihoods.

Keep the means at −1 and 1 and variances at one. Set initial masses to 0.8 and 0.2. Predict the first responsibilities at zero.

The two densities are identical there, so the posterior matches the prior masses of 0.8 and 0.2. Inspect the first expectation step before updating the parameters.

Why use a weighted mean in the maximization step?|Each point contributes in proportion to its component responsibility|Weights force equal cluster sizes|They remove the need for normalization

The expected complete-data objective includes each observation once per component with its posterior probability as a coefficient.

scikit-learn · Gaussian mixture models and EM|https://scikit-learn.org/stable/modules/mixture.html
"""

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

x = np.array([-2.2, -1.8, -1.2, -0.6, 0.0, 0.8, 1.1, 1.8, 2.4])[:, None]
mu, variance, mass = np.array([-1.0, 1.0]), np.ones(2), np.array([0.5, 0.5])
last = -np.inf
for step in range(15):
    joint = norm.logpdf(x, loc=mu, scale=variance**0.5) + np.log(mass)
    logp = logsumexp(joint, axis=1, keepdims=True)
    r = np.exp(joint - logp)
    if step in (0, 1, 5, 14):
        print(
            step, "log L", round(logp.sum(), 4), "zero responsibilities", r[4].round(3)
        )
    assert logp.sum() >= last - 1e-8
    np.testing.assert_allclose(r.sum(1), 1)
    last = logp.sum()
    n = r.sum(0)
    mass = n / len(x)
    mu = (r * x).sum(0) / n
    variance = np.maximum((r * (x - mu) ** 2).sum(0) / n, 1e-6)
