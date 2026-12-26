"""Detect unusual observations

A sensor occasionally emits large spikes. A robust center and scale can expose those spikes without fitting a classifier. The median absolute deviation is the median distance to the median.

Estimate center and scale on a reference period, then score new observations by distance in scale units. SciPy can rescale MAD to estimate standard deviation under a normal distribution. The cutoff is an engineering choice to validate against actual incidents.

Find the reference median and the median absolute deviation before scaling. Which incoming value is most suspicious?

The reference median is 10. The ordered absolute deviations are 0, 1, 1, 1, 1, 2, 2, so the raw median deviation is 1. The normal-consistency correction changes the scale to about 1.483. The value 35 is about 16.86 such units from the median.

Replace the reference period with a constant. What should a production system do when the scale vanishes?

An explicit guard should trigger a diagnostic. A justified physical noise floor or a separate exact-change rule can replace division by zero. A silent tiny denominator exaggerates harmless changes.

Why keep a separate reference period?|Anomalies can distort a fitted baseline|It guarantees no false alarms|It removes the need for validation

Even robust statistics can drift when many unusual readings enter the reference.

SciPy · Median absolute deviation|https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html
"""

import numpy as np
from scipy.stats import median_abs_deviation

reference = np.array([8, 9, 9, 10, 11, 11, 12])
incoming = np.array([10, 12, 35])
scale = median_abs_deviation(reference, scale="normal")
if scale == 0:
    raise ValueError("Review the sensor noise floor")
z = abs(incoming - np.median(reference)) / scale
print(z, incoming[z > 3])
assert (z > 3).tolist() == [False, False, True]
