# Can preprocessing see tomorrow?

A forecasting model receives hourly readings from several buildings. During development, a student standardizes the entire history once, then cuts off the last month for evaluation. No future labels enter training, yet each training reading has already been shifted using the future month’s statistics. Information from evaluation has slipped into the fitted pipeline. This is a form of leakage.

A split is a simulation of deployment. If the model must forecast next month for familiar buildings, preserve time order and respect when each feature becomes available. If it must work in a new building, hold out whole buildings. Randomly scattering adjacent readings can create near copies across both sides. Those three tests can produce different scores because they ask different questions.

After you choose the boundary, distinguish learning a transformation from applying one. `fit` computes state, such as a median or a scale. `transform` uses existing state on new rows. An imputer, scaler, vocabulary or feature selector belongs inside the training procedure. In cross-validation, that procedure begins again for every fold.

## Watch a single future value change the past

Take two training measurements, 2 and 6, and one held-out reading, 10. Standardization subtracts the fitted mean and divides by the fitted standard deviation. Use the population convention with denominator equal to the number of fitting rows.

| Fitting rows | Mean | Variance | Transformed 2 | Transformed 10 |
| --- | --- | --- | --- | --- |
| 2, 6 | 4 | 4 | −1 | 3 |
| 2, 6, 10 | 6 | 32 / 3 | −1.225 | 1.225 |

For the training-only fit, the two squared deviations from 4 are 4 and 4. Their average is 4, so the scale is 2. A reading of 10 lands three training standard deviations above the mean. Including the held-out row moves the mean to 6 and increases the scale to about 3.266. A genuinely unusual observation begins to look ordinary.

The effect on a final accuracy score depends on the estimator. A model with an intercept might absorb an affine change, while distances, penalties and early training dynamics can respond strongly. The procedural test is more reliable than hoping leakage will show up as a suspicious score.

### Quick check

With the training-only fit unchanged, what standardized value should a new measurement of −2 receive?

> Subtract the stored mean of 4 and divide by the stored scale of 2.

**-3**. A transformed value may fall far outside the range occupied by the training rows. Standardization imposes no hard bounds.

## Derive the lab’s surprisingly large number

The pipeline first sees `[1, missing, 3]`. The median of the observed values is 2. Imputation produces `[1, 2, 3]`, so the scaler learns mean 2 and variance `(1 + 0 + 1) / 3`. The scale is approximately 0.8165. The held-out value 100 therefore becomes `98 / 0.8165`, or about 120.025.

The large result tells you that the evaluation point is far from the fitting distribution on this feature. Check the units and look for a distribution change before clipping anything. The final assertion inspects the fitted mean directly. Another useful guard is to save a transformed training row and verify that replacing the entire held-out set leaves its representation unchanged.

## Change the split while keeping the classifier fixed

Suppose each machine has an almost constant signature. Can a nearest-neighbor classifier look perfect while learning to recognize the machine instead of a transferable pattern? Compare two evaluations of the same table.

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

x = np.array([0., 0.1, 10., 10.1, 20., 20.1, 30., 30.1])[:, None]
y = np.repeat([0, 1, 0, 1], 2)

def evaluate(train, test):
    model = KNeighborsClassifier(n_neighbors=1).fit(x[train], y[train])
    return model.score(x[test], y[test])

seen = evaluate([0, 2, 4, 6], [1, 3, 5, 7])
new = evaluate([0, 1, 2, 3], [4, 5, 6, 7])
print(seen, new)
assert seen == 1.0 and new == 0.5
```

In the first split every test reading has a nearby partner from its own machine. In the second, all test rows are closest to the training machine near 10, so they all receive class 1. Only half are correct. Four toy machines establish a possible failure mode. You would need many held-out groups to estimate deployment performance precisely.

## Protect a rolling target

A feature uses the past seven days ending on day `t`. Its target is total demand on days `t+1` through `t+7`. Validation starts at the beginning of day 101, when data through day 100 are available. What is the latest training origin whose target is fully known? Can validation features use historical readings from training dates?

> Assign an availability date to every feature and label. Check the end of the target window.

### Worked solution

The target for origin 93 ends on day 100. Origin 94 would require day 101 and must wait. Historical readings can enter a validation feature if they would be known at prediction time. Overlap in past inputs is often realistic. Future targets crossing the fit boundary are a different matter. Record the origin, last feature timestamp and last label timestamp for each row, and assert the availability constraints before fitting.
