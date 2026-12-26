# Which trees can evaluate an example they never saw?

Decision trees can change substantially when a few training rows change. Bagging trains many trees on bootstrap samples, then combines their predictions. Each bootstrap sample draws as many rows as the original dataset with replacement. Some rows appear several times while others are absent. Those absences provide a useful source of predictions for training-set observations.

For a particular observation, call a tree eligible if that observation did not occur anywhere in the tree’s training draw. The eligible trees form the observation’s out-of-bag ensemble. Different observations receive votes from different subsets of the forest. Reporting a single accuracy without the coverage or number of votes can hide how little evidence some rows received.

Averaging works best when the members make different errors. Randomly sampling rows and considering subsets of features at splits can reduce similarity between trees. Duplicating the same fitted tree many times would preserve all its mistakes. The number of trees and the dependence between their predictions both matter.

## Count eligible voters on a toy forest

Four original observations have IDs 0 through 3. Each of four trees gets a four-row bootstrap draw. Mark every ID missing from each draw.

| Tree | Drawn IDs | Eligible IDs |
| --- | --- | --- |
| A | 0, 0, 1, 3 | 2 |
| B | 1, 1, 3, 3 | 0, 2 |
| C | 2, 2, 2, 3 | 0, 1 |
| D | 0, 1, 2, 3 | None |

Row 0 gets two votes, row 1 gets one, row 2 gets two and row 3 gets none. Coverage is three quarters. The final tree is useful for future inputs but contributes nothing to this particular out-of-bag evaluation. Computing `argmax` on row 3’s all-zero vote vector would silently invent a vote for the first class.

For n observations, the probability of missing one specified row on a single draw is `1 − 1/n`. Missing it on all n independent draws has probability `(1 − 1/n)ⁿ`, which approaches roughly 0.368 for large n.

### Quick check

For n equal to four, what is the probability that one particular row is absent from a four-draw bootstrap sample? Round to three decimal places.

> Multiply the probability of missing it on each independent draw. A row can occur repeatedly.

**0.316**. The exact probability is `(3/4)⁴ = 81/256`. At this small size the large-sample approximation is visibly different.

## Trace a vote from the draw to the accuracy

The lab draws 150 indices for each of sixty trees. `bincount(draw, minlength=n)` keeps a count for every original row, including trailing IDs never drawn. The zero entries identify the out-of-bag rows. Fitting uses `x[draw]` and `y[draw]`, so repeated indices influence the fitted tree with their full multiplicity.

Each eligible row contributes one vote at the column of its predicted class. The expected vote count is about 22. The recorded mean is 21.9 and every row receives at least one vote. The reported accuracy near 0.953 uses only covered rows. The code combines hard labels. A forest implementation that averages leaf class probabilities can return a different decision on a close vote.

## Estimate coverage before training any trees

Simulate many forests by tracking only whether each ID occurred. Compare the empirical coverage against an exact calculation for a fixed number of independent trees.

```python
import numpy as np

rng = np.random.default_rng(6)
n, trees = 20, 3
draws = rng.integers(n, size=(5000, trees, n))
eligible = (draws != 0).all(axis=2)
observed = eligible.any(axis=1).mean()
miss = (1 - 1/n)**n
expected = 1 - (1 - miss)**trees
print(round(observed, 3), round(expected, 3))
assert abs(observed - expected) < .03
```

By symmetry it is enough to track row zero. For it to receive no eligible vote, every tree must include it. The complement gives coverage near 0.736. Adding trees makes uncovered observations rarer. The simulation uses independent draws across trees, an assumption to revisit when reusing bootstrap samples.

## Audit a forest trained on repeated sensor readings

A monitoring dataset contains ten readings from each physical device. A tree omits one row but uses nine other rows from the same device. The intended evaluation concerns newly installed devices. Explain why ordinary row-level out-of-bag accuracy may be optimistic and propose an alternative.

> Identify the unit whose identity must remain unseen. Change the bootstrap draw and the eligibility test together.

### Worked solution

The tree can recognize a device-specific baseline from its other readings. Omitting one row tests a new measurement on a familiar device. Draw complete device IDs with replacement and train on all rows belonging to the selected devices. A device is eligible only for trees that omitted the entire ID. Aggregate its predictions with a documented weighting rule and check device-level coverage. Reserve a separate collection of new devices if out-of-bag results have been used repeatedly to choose settings.
