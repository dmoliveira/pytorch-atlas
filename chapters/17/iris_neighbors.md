# Can two classifiers agree on a score for different reasons?

A botany student has measured sepals and petals on a flower. One approach looks for similar measured specimens and asks which species is common among them. Another fits one set of class scores across the whole training collection. Both can predict the same species on a clear case. Their decisions can diverge near the boundary between species.

A k-nearest-neighbor classifier stores the reference measurements. For a query it finds the k closest training rows under a chosen distance and, in the uniform version here, chooses the most frequent class. Local density and the measurement units matter. Multiplying a feature by ten multiplies its squared contribution to Euclidean distance by one hundred.

Multiclass logistic regression learns a linear score plus an intercept for each class. The difference between any two class scores is an affine function, so their pairwise boundaries are flat in the input feature space. Standardization changes the coordinates in which distances and regularization operate. Estimate the transformation from the training rows and reuse it for the query.

## Change a neighbor by changing the units

Consider an illustrative two-feature problem using lengths in centimeters. The query is `[5, 2]`. Three training examples have already been assigned classes. Compare the nearest reference using original units and using training scale factors of 2 cm for the first measurement and 0.2 cm for the second. A common centering shift cancels in every pairwise difference.

| Specimen | Measurement | Class | Raw squared distance | Scaled squared distance |
| --- | --- | --- | --- | --- |
| A | 5.6, 2 | 0 | 0.36 | 0.09 |
| B | 5, 2.2 | 1 | 0.04 | 1 |
| C | 6, 2.2 | 1 | 1.04 | 1.25 |

Under raw distance, B is closest. In scaled coordinates, A differs by 0.3 scale units along the first axis, while B differs by an entire scale unit along the second. The nearest label changes from 1 to 0. Choosing a metric is part of specifying which physical differences should count as evidence.

### Quick check

For a new specimen `[5.4, 2.1]`, what is its squared distance to the same query after scaling by 2 and 0.2?

> Divide the two coordinate differences by their respective scales before squaring and adding.

**0.29**. The normalized differences are 0.2 and 0.5. Their squares sum to 0.04 plus 0.25.

## Read all nine cells of the iris report

The lab loads four measurements per flower. The stratified split places 45 of 150 examples in the test group, with fifteen per species. Each pipeline fits its scaler on the same 105 training rows. One classifier uses five neighbors and the other fits logistic regression. Keeping the split fixed makes their predictions comparable row by row.

The recorded matrices have diagonal counts 15, 14 and 13. Their sum gives 42 correct out of 45, about 93.3 percent. One versicolor is called virginica and two virginicas are called versicolor. All setosa examples are correctly assigned on this split. Even identical confusion matrices do not establish that the same individual flowers were missed. Keep the test IDs when comparing models.

## Build different error sets with identical reports

Create two prediction arrays for six binary examples. Compute their confusion matrices and inspect the positions where they disagree. Could either matrix alone tell you whether the methods make complementary errors?

```python
import numpy as np
from sklearn.metrics import confusion_matrix

truth = np.array([0, 0, 0, 1, 1, 1])
a = np.array([1, 0, 0, 0, 1, 1])
b = np.array([0, 1, 0, 1, 0, 1])
first = confusion_matrix(truth, a)
second = confusion_matrix(truth, b)
print(first, np.flatnonzero(a != b).tolist())
np.testing.assert_array_equal(first, second)
assert (a != b).sum() == 4
assert not np.any((a != truth) & (b != truth))
```

Both methods have one false positive and one false negative. They disagree on four rows and never fail together. An observer who knows the answers could always select a correct prediction. A real ensemble would need an additional signal to decide which prediction to trust. A two-way vote ties on every disagreement.

## Evaluate a feature cost reduction

Measuring two of the four features requires an extra instrument. Design a comparison that decides whether the two cheaper features are sufficient without repeatedly tuning on the test rows.

> Choose the feature sets and model settings inside a training-only procedure. Preserve an untouched evaluation population.

### Worked solution

Reserve the final test split once. Within the remaining rows, use matched stratified folds to compare the two feature sets, fitting the scaler independently within each fold. Tune the neighbor count or regularization there. Specify an acceptable loss of accuracy and inspect which species absorb the errors. Refit the selected pipelines and compare their predictions on the same untouched test observations. Report the saved measurement cost alongside the uncertainty from the small test set.
