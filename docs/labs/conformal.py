"""Build a prediction interval from residuals

A point prediction omits the size of a plausible error. Fit a regression model on training rows, then score fresh calibration rows by absolute residual. For target coverage 1 − alpha, take the ceiling of (n + 1) times (1 − alpha) as a one-based rank among n calibration scores.

Add and subtract that ranked residual from each future prediction. Under exchangeability of calibration and future scores this gives marginal coverage for a new observation. It does not guarantee coverage for each feature value or every realized test set. Compare two regions with deliberately different noise scales.

With 199 calibration examples and 90 percent target coverage, which one-based rank should you use?

Rank 180 because (199 + 1) × 0.9 is 180. In a zero-based sorted array use index 179.

Request 99.9 percent coverage without increasing the calibration set. What interval does the conservative rule give?

The ceiling of 200 × 0.999 is 200. There is no 200th calibration value. The conservative choice is infinite radius. More calibration examples are needed for a finite interval at that level.

Which split should supply the absolute errors used for the radius?|Calibration rows unseen during model fitting|The training residuals|The final test targets

Using in-sample errors can make the radius too small. The calibration points must be scored using the same fixed rule as future points.

Angelopoulos & Bates · A Gentle Introduction to Conformal Prediction (2021)|https://arxiv.org/abs/2107.07511
"""

import math

import numpy as np
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(37)
x = rng.uniform(-1, 1, size=(2799, 1))
y = 2 * x[:, 0] + rng.normal(size=len(x)) * np.where(x[:, 0] < 0, 0.2, 1.0)
model = LinearRegression().fit(x[:600], y[:600])
errors = np.abs(y - model.predict(x))
scores = errors[600:799]
alpha = 0.1
rank = math.ceil((len(scores) + 1) * (1 - alpha))
q = np.sort(scores)[rank - 1] if rank <= len(scores) else np.inf
covered = errors[799:] <= q
low = x[799:, 0] < 0
print(f"rank {rank}   radius {q:.3f}   overall {covered.mean():.3f}")
print(f"quiet {covered[low].mean():.3f}   noisy {covered[~low].mean():.3f}")
assert (scores <= q).sum() >= min(rank, len(scores))
