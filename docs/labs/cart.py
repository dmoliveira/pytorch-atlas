"""Choose a split like a tree

A conveyor belt routes packages by weight. Each proposed threshold produces two label distributions. Gini impurity is one minus the sum of squared class probabilities. It equals the chance that two independent labels drawn from a node disagree.

Evaluate all midpoints between distinct weights. Subtract the weighted child impurities from the parent impurity. Weighting matters because a perfectly pure child of size one explains very little of a large parent. Fit a one-level tree and check your arithmetic against its chosen split.

For four packages of each class at the root, what is the initial impurity?

Each class has probability one half. The impurity is 1 − (1/2)² − (1/2)² = 0.5.

Change the first label to one. Recompute the best split and compare its gain. Can a perfectly pure child ever have negative impurity?

The best split after the change is 5.5, with a gain of 0.16875 instead of the original 0.3. The right child contains only ones. A pure node always has impurity zero because one class has probability one.

How should two child impurities be combined?|Weight each by its fraction of samples|Always add them with equal weights|Keep only the smaller impurity

The split score is the expected impurity of the child reached by a randomly selected training sample.

scikit-learn · Decision trees and CART|https://scikit-learn.org/stable/modules/tree.html
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier

x = np.arange(1.0, 9.0)
y = np.array([0, 0, 0, 1, 0, 1, 1, 1])


def gini(labels):
    p = np.bincount(labels) / len(labels)
    return 1 - p @ p


gains = []
for i in range(1, len(y)):
    children = (i * gini(y[:i]) + (len(y) - i) * gini(y[i:])) / len(y)
    gains.append(gini(y) - children)
thresholds = (x[1:] + x[:-1]) / 2
tree = DecisionTreeClassifier(max_depth=1, random_state=4).fit(x[:, None], y)
chosen = tree.tree_.threshold[0]
print("midpoints", thresholds, "gains", np.round(gains, 3))
print("tree chose", chosen)
assert np.isclose(gains[list(thresholds).index(chosen)], max(gains))
