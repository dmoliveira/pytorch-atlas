# Which question should a decision tree ask first?

An inspection system receives one measured width for every package. Its first question can only compare that width with a threshold. Where should the threshold go? A good split creates child groups whose labels are easier to predict, while recognizing that a small pure group may leave a large confused group behind.

CART classification trees often measure impurity using `G = 1 − Σpₖ²`. Imagine drawing two labels independently with replacement from the current node. They match with probability `Σpₖ²`. Gini impurity is the probability they differ. A pure node gives zero. A balanced binary node gives one half.

The gain from a candidate split equals parent impurity minus the weighted average of the two child impurities. Weight each child by its fraction of the parent samples. This estimates the expected remaining impurity for a randomly chosen training observation after the question has been answered. A greedy tree chooses the best available local improvement.

## Compare three thresholds on the same six packages

Sort widths as 1 through 6. The corresponding labels are `[0, 0, 1, 0, 1, 1]`. The parent has three of each class. Consider midpoint thresholds, sending observations less than or equal to the threshold left. Counts below are ordered as class zero, class one.

| Threshold | Left counts | Right counts | Weighted impurity | Gain |
| --- | --- | --- | --- | --- |
| 1.5 | 1, 0 | 2, 3 | 0.400 | 0.100 |
| 2.5 | 2, 0 | 1, 3 | 0.250 | 0.250 |
| 3.5 | 2, 1 | 1, 2 | 0.444 | 0.056 |

At threshold 2.5 the left group is pure. The right group has proportions one quarter and three quarters. Its impurity is `1 − 1/16 − 9/16 = 0.375`. It accounts for four sixths of the observations, giving remaining impurity 0.25. Averaging the two children equally would underestimate the contribution of this larger group.

### Quick check

At threshold 4.5 the left labels are `[0, 0, 1, 0]` and the right labels are both one. What is the gain?

> Compare the group sizes and class proportions with the threshold at 2.5. Gini impurity is unchanged by swapping class names.

**0.25**. The four-point child again contributes `4/6 × 0.375`. Both thresholds are optimal here.

## Explain why the assertion accepts more than one threshold

The lab uses eight strictly increasing feature values. It visits every boundary between consecutive observations. Each slice of labels corresponds to one possible partition. `bincount` obtains the class frequencies, and the vector dot product squares and sums the proportions.

The largest gain is 0.3 at both 3.5 and 5.5. The recorded estimator chooses 3.5. Verifying that its gain is maximal tests the mathematical rule while allowing equivalent ties. A test that always expected 3.5 could reject another correct implementation. With repeated feature values, restrict the search to boundaries between distinct values so the chosen question can actually separate the proposed groups.

## Give an observation extra weight

A rare package represents several identical shipments. Compare a weighted split with the result of literally duplicating its training row. Then compare with the ordinary unweighted fit.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier

x = np.arange(4)[:, None]
y = np.array([0, 1, 0, 1])
weight = np.array([1, 1, 1, 5])
def stump():
    return DecisionTreeClassifier(max_depth=1, random_state=0)

weighted = stump().fit(x, y, sample_weight=weight)
rows = np.repeat(np.arange(4), weight)
repeated = stump().fit(x[rows], y[rows])
plain = stump().fit(x, y)
print(plain.tree_.threshold[0], weighted.tree_.threshold[0])
np.testing.assert_allclose(weighted.predict_proba(x), repeated.predict_proba(x))
assert weighted.tree_.threshold[0] == 2.5
```

The last point now carries five eighths of the total weight. Isolating it leaves only three units in the mixed child. The two weighted representations agree for this unconstrained stump. A minimum leaf rule based on distinct sample counts can distinguish repeated rows from weights. Keep track of whether a constraint uses observations or mass.

## Show why a greedy first step can miss a good tree

Use all four equally likely XOR inputs. Compute the Gini gain from splitting on either single feature at the root. Explain how a tree of depth two can still classify every row and what a strict positive-gain stopping rule would do.

> For each value of the first switch, count both labels. Then split each resulting group by the other switch.

### Worked solution

Each feature creates two equally sized groups containing one positive and one negative. Their weighted impurity remains one half, so either root gain is zero. Within either child the remaining switch perfectly separates the two examples. A depth-two tree can therefore reach four pure leaves. A requirement of strictly positive immediate gain blocks the first step. Feature interactions can make local split quality a poor guide to the usefulness of subsequent questions.
