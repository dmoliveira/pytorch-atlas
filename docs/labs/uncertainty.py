"""Bootstrap a paired difference

A model wins on average. Could a few examples explain the difference? Compute one absolute-error difference for every held-out case and repeatedly resample those paired differences with replacement.

The middle 95 percent of resampled means gives a percentile interval. The exercise assumes independent cases and fixed trained models. Correlated readings need a block or group bootstrap. Training randomness requires repeated fits. A small sample makes the estimate especially rough.

What is the mean of the ten paired differences B minus A? If the numbers are errors, which method looks better on this sample?

The ten A values sum to 30 and the B values sum to 22. The paired mean difference is (22 − 30) / 10 = −0.8. Lower is better for an error, so B has the smaller sample mean. Resampling differences keeps the pairs intact.

Add one large regression for model B. Check the interval and inspect individual differences. What does a negative sign mean?

With error B minus error A, negative favors B. A large positive outlier shifts the mean upward and can widen the interval to include zero. Report the raw cases alongside it.

Why resample paired differences?|Preserve per-example difficulty|Force an interval below zero|Increase the test set size

Each resampled case contributes both models’ errors on exactly the same target.

SciPy · Paired bootstrap intervals|https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
"""

import numpy as np
from scipy.stats import bootstrap

a = np.array([2.0, 3, 2, 4, 2, 7, 1, 4, 2, 3])
b = np.array([1.0, 2, 2, 3, 1, 5, 2, 3, 1, 2])
delta = b - a
result = bootstrap(
    (delta,), np.mean, method="percentile", n_resamples=5000, random_state=3
)
print("B minus A", delta.mean(), result.confidence_interval)
