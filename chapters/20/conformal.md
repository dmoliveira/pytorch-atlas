# How wide should a prediction interval be?

A point forecast estimates when a build will finish. The scheduler also needs a range of plausible completion times. A model trained to minimize squared error gives a prediction but does not automatically tell you how large its future mistakes will be. Split conformal prediction uses an additional set of labeled cases to calibrate a range.

First fit the predictor on a training set. Freeze its decisions before looking at the calibration labels. For each calibration case, record the absolute difference between the true outcome and its prediction. Large scores indicate poor agreement. Choose a high order statistic of these scores as a radius. Around a new prediction `ŷ`, return the interval `[ŷ − q, ŷ + q]`.

The key assumption is exchangeability of the calibration and new cases for the fixed scoring procedure. Intuitively, the new score should be able to occupy any rank among the calibration scores and itself. With distinct scores each rank is equally likely. Including ties conservatively can increase coverage. A change in workload, time trend or reused calibration labels can undermine that reasoning.

## Choose the finite-sample rank by hand

Suppose nine calibration errors in increasing order are `[1, 1.5, 2, 2.5, 3, 3.5, 4, 6, 9]` minutes. There will be ten possible positions for a new score among them. For target coverage `1 − α`, use one-based rank `ceil((n + 1)(1 − α))`.

| Target | Rank calculation | Radius | Interval around 30 |
| --- | --- | --- | --- |
| 70% | ceil(10 × 0.70) = 7 | 4 | 26 to 34 |
| 80% | ceil(10 × 0.80) = 8 | 6 | 24 to 36 |
| 90% | ceil(10 × 0.90) = 9 | 9 | 21 to 39 |
| 95% | ceil(10 × 0.95) = 10 | Infinite | All real values |

There is no tenth calibration error. Returning an unbounded interval is the conservative rule for this simple method when the requested rank exceeds the calibration count. Using the largest observed error instead would silently offer only the lower rank. More calibration observations allow finer coverage choices.

### Quick check

With 39 calibration examples and a target coverage of 90 percent, which one-based rank should determine the radius?

> Include the new case in the number of possible ranks. Multiply forty by the target fraction.

**36**. In a sorted Python array this corresponds to index 35. The difference between mathematical ranks and zero-based indices matters near the upper tail.

## Separate the three datasets in the lab

The first 600 points fit a linear model. The next 199 form the calibration group, and the remaining 2,000 evaluate coverage. The code computes residuals for convenience in one array but uses only the calibration slice to set the radius. The chosen rank is 180, corresponding to array position 179. The recorded radius is about 1.54.

Negative inputs have a much smaller noise scale than positive ones. The overall test coverage near 0.933 accompanies nearly complete coverage in the quiet region and only about 0.872 in the noisy region. The usual guarantee is marginal over the calibration sample and the next observation. It does not require every subgroup or every realized test batch to reach the target.

## Enumerate the possible held-out ranks

With ten distinct errors, take each one in turn as the unseen score and use the other nine for calibration. Compare the conservative rank for 90 percent coverage with an accidental one-rank reduction.

```python
import math
import numpy as np

scores = np.arange(1., 11.)
rank = math.ceil(len(scores) * .9)
coverage = []
for chosen in (rank, rank - 1):
    hits = []
    for i, value in enumerate(scores):
        calibration = np.sort(np.delete(scores, i))
        hits.append(value <= calibration[chosen - 1])
    coverage.append(sum(hits))
print(coverage)
assert coverage == [9, 8]
```

At rank nine, only the largest held-out score exceeds its calibrated radius. Dropping one rank loses another case. Enumeration makes the exchangeable-rank argument visible without estimating a distribution from random simulation.

## Improve local usefulness without reusing the test labels

A team wants narrower intervals in the quiet region and wider ones in the noisy region. Propose a normalized score using a fitted positive scale function `s(x)`. Describe how to construct the interval and evaluate whether it helps.

> Learn the scale using training data. Apply the exact same normalization to calibration errors and the unknown future error.

### Worked solution

Fit the point and scale models without using calibration or test outcomes. Keep the predicted scale positive with a declared lower bound. Calibrate the scores `abs(y − ŷ) / s(x)` using the same finite-sample rank. For a new input return `ŷ ± q s(x)`. Report coverage and average interval width overall and by region on fresh observations. A good scale model can improve local efficiency while the basic guarantee remains marginal. If formal group-specific coverage is required, predefine groups and consider separate calibration with enough examples in each.
