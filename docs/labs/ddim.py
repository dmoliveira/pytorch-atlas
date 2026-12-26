"""Run a deterministic reverse trajectory

Return to the two-point distribution. Start with Gaussian noise at nearly zero signal strength. At each reverse step use the exact posterior mean to estimate the clean value, reconstruct the expected noise and recombine the two estimates at a higher signal strength. This is the zero-randomness DDIM update on a toy schedule.

Hold initial noise fixed when comparing schedules. The denoiser here is analytic, separate from the learned network in the preceding experiment. A deterministic sampler can still produce a distribution because its starting values are random. Measure both distance from the two valid points and the balance of positive and negative outcomes.

With a single jump from almost pure noise to a clean estimate, will most samples land near zero or near the valid modes?

Near zero. At very low signal strength the conditional mean is close to zero, and a single jump has no later step to refine that estimate.

Force all starting values positive. Why can output distance look excellent while the generator remains inadequate?

The posterior mean preserves sign in this symmetric example, and positive starts lead to positive results on this schedule. Samples can sit close to +1 while missing the entire negative mode. Measure coverage alongside distance.

What changes between two deterministic runs if every setting and initial noise is identical?|Nothing in this calculation|A fresh noise draw at every step|The posterior formula

At zero stochasticity each step is a deterministic function of the current value and the selected signal strengths.

Song, Meng & Ermon · Denoising Diffusion Implicit Models (2020)|https://arxiv.org/abs/2010.02502
"""

import numpy as np

initial = np.random.default_rng(42).standard_normal(4096)


def sample(start, steps):
    x = start.copy()
    schedule = np.linspace(0.01, 1.0, steps + 1)
    for a, b in zip(schedule, schedule[1:]):
        sigma = np.sqrt(1 - a * a)
        clean = np.tanh(a * x / sigma**2)
        noise = (x - a * clean) / sigma
        x = b * clean + np.sqrt(1 - b * b) * noise
    return x


for steps in (1, 4, 16, 64):
    generated = sample(initial, steps)
    distance = np.abs(np.abs(generated) - 1).mean()
    print(
        f"{steps:2} steps   distance {distance:.4f}   positive {(generated > 0).mean():.3f}"
    )
    np.testing.assert_array_equal(generated, sample(initial, steps))
    assert np.isfinite(generated).all()
