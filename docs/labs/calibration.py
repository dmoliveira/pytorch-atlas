"""Cool an overconfident classifier

An instrument emits scores three times larger than the logits used to generate its labels. Fit a positive temperature on a calibration set by minimizing negative log likelihood. Divide future logits by that temperature and evaluate on fresh observations.

The sign of a binary logit survives division by a positive number, so class predictions at threshold one half remain unchanged. The probabilities can move substantially. Here a single scale matches the deliberate distortion. Real models can have different errors by region or class that this one parameter cannot repair.

If the logits were multiplied by three, which temperature would restore the original probabilities in the population?

A temperature of three undoes the multiplication. A finite sample may give a slightly different estimate because its labels are random.

Evaluate a decision rule at probability 0.8 before and after scaling. Is the prediction count invariant?

The original boundary on the raw score is log(4). After scaling the same probability threshold requires a raw score of T times log(4). For T greater than one fewer examples may pass it.

Which data should determine the temperature?|A held-out calibration split|The final test labels|Only the maximum logit in each batch

Fitting the scale consumes label information. Keep an independent set for the final assessment.

Guo et al. · On Calibration of Modern Neural Networks (2017)|https://proceedings.mlr.press/v70/guo17a.html
"""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

rng = np.random.default_rng(33)
true = rng.normal(0, 1.8, 4000)
y = rng.binomial(1, expit(true))
raw = 3 * true


def nll(t, subset):
    z = raw[subset] / t
    return (np.logaddexp(0, z) - y[subset] * z).mean()


cal, test = slice(0, 2000), slice(2000, None)
fit = minimize_scalar(lambda t: nll(t, cal), bounds=(0.2, 10), method="bounded")
assert fit.success
for t in (1.0, fit.x):
    p = expit(raw[test] / t)
    print(
        f"T={t:.3f}   test loss={nll(t, test):.3f}   accuracy={((p > 0.5) == y[test]).mean():.3f}"
    )
    np.testing.assert_array_equal(p > 0.5, raw[test] > 0)
