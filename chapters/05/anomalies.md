# How unusual is a reading of 35?

A vibration monitor reports 35 units. During startup this might be routine. At idle it might be the largest value seen all week. An anomaly score begins with a reference population. Decide which operating mode, instrument and time period define ordinary behavior. Mixing incompatible regimes can hide a meaningful deviation.

One simple detector measures distance from a typical value in units of typical spread. The mean and standard deviation work well in many settings, but a few extreme reference values can move both quantities in the direction of a fault. A robust alternative uses the median for location and the median absolute deviation, MAD, for scale.

To obtain MAD, first find the middle observation in sorted order. Compute each observation’s absolute distance from that center, sort the distances and take their median. A distant point can get farther away without changing most distances or the middle rank. Robustness has limits. A sustained change can eventually become the majority of the reference window and redefine what the detector considers ordinary.

## Score a short reference window

Consider five confirmed idle readings, 18, 19, 20, 21 and 30. The middle reading is 20. Work out the distances before applying a scaling convention.

| Reading | Signed distance | Absolute distance |
| --- | --- | --- |
| 18 | −2 | 2 |
| 19 | −1 | 1 |
| 20 | 0 | 0 |
| 21 | 1 | 1 |
| 30 | 10 | 10 |

The sorted distances are `[0, 1, 1, 2, 10]`. Raw MAD is 1. For a standard normal variable, the middle half lies roughly between −0.67449 and +0.67449. Dividing raw MAD by 0.67449 expresses spread on a scale comparable to the standard deviation of a normal population. Here that gives about 1.4826 units.

A new value of 25 has absolute deviation 5, so its score is about `5 / 1.4826 = 3.37`. A threshold of three would flag it for investigation. This score measures distance. It does not assign a probability to a fault. Real sensor distributions can be asymmetric, discrete or strongly dependent across time.

### Quick check

Replace the largest reference reading, 30, with 300. What is the new raw MAD?

> Check the center first. Then locate the middle absolute distance after replacing only the largest one.

**1**. The median stays at 20. The largest distance changes to 280, while the third smallest distance remains 1.

## Understand the scale argument and the guard

The reference window in the lab is symmetric around 10. Its sorted absolute distances are `[0, 1, 1, 1, 1, 2, 2]`. The call to `median_abs_deviation` with `scale="normal"` performs the normal-scale conversion. Applying that factor a second time would shrink the resulting scores.

The incoming array is scored against the fixed reference. A value of 12 sits about 1.35 scale units away. The value 35 sits about 16.86 units away. The guard for a zero scale protects the division. With a coarsely rounded instrument, even a window containing several distinct values can have zero MAD if a majority exactly equal the median. Inspect sensor resolution before picking a fallback.

## Detect a point hidden by the reference mean

Contaminate a small reference period with a single extreme reading. Compare the distance of the same new observation using two choices of center and spread.

```python
import numpy as np
from scipy.stats import median_abs_deviation

ref = np.array([8., 9., 10., 10., 11., 12., 100.])
new = 18.
ordinary = abs(new - ref.mean()) / ref.std()
robust = abs(new - np.median(ref)) / median_abs_deviation(ref, scale="normal")
print(round(ordinary, 2), round(robust, 2))
assert ordinary < 1 and robust > 5
```

The mean moves above 22 and the standard deviation exceeds 30, giving a score below 0.2. The median stays at 10 and the raw MAD is 1. The robust score is about 5.4. Remove 100 and repeat. Compare how far each score moves and say which reference assumptions match the equipment.

## Diagnose a detector that goes quiet

A detector recomputes its reference from the latest 101 readings. A genuine shift raises every new reading by ten units. Alerts start immediately and gradually disappear while the equipment remains shifted. Explain the pattern and propose a monitoring design that distinguishes isolated spikes from persistent drift.

> Count how many new-regime values are needed to control the median. Consider keeping a second reference.

### Worked solution

Once at least 51 well-separated shifted values occupy the window, the median lies in the new regime. During the transition, spread can also increase and suppress scores. Track a rolling detector for short-lived spikes alongside a fixed, reviewed reference for changes in location. Plot the rolling median against that baseline and flag sustained deviations with a documented persistence rule. Only refresh the long-term reference after confirming an intended operating change. Evaluate both detection delay and false alarms on historical periods with known transitions.
