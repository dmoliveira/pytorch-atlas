"""Predict with the trees that missed a row

A bootstrap sample draws n rows with replacement from n examples. A specific row is absent with probability (1 − 1/n) raised to n, roughly 37 percent for large n. Each such omission creates an out-of-bag prediction opportunity.

Build a small forest by hand, drawing fresh samples and allowing random subsets of features at each split. Accumulate votes only for omitted rows. Report coverage separately from accuracy. An out-of-bag score can help compare settings, but repeated selection on it still calls for an independent final test.

With 60 trees on 150 rows, roughly how many eligible votes do you expect per row?

About 22 votes. A row is absent from each bootstrap with probability (149/150)¹⁵⁰, which is close to 0.367. Multiply by 60.

Reduce the forest to two trees. Why would including rows with no votes in the reported accuracy be misleading?

Many rows appear in both training draws. Their all-zero vote vectors have no prediction. Taking argmax would invent class zero for them, confounding coverage with class frequency.

Which votes can estimate an out-of-bag prediction for one flower?|Trees whose bootstrap sample excluded that flower|Every trained tree|Only trees that classified it correctly in training

Inclusion in a training draw can make the prediction optimistic. An omitted flower receives a prediction from a tree fitted without its row.

Breiman · Random Forests (2001)|https://veridicaldatasciencebook.stat.berkeley.edu/~breiman/randomforest2001.pdf
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

x, y = load_iris(return_X_y=True)
rng = np.random.default_rng(14)
n = len(y)
votes = np.zeros((n, 3), dtype=int)
trees = 60
for t in range(trees):
    draw = rng.integers(n, size=n)
    missing = np.flatnonzero(np.bincount(draw, minlength=n) == 0)
    tree = DecisionTreeClassifier(max_features="sqrt", random_state=t)
    tree.fit(x[draw], y[draw])
    if len(missing):
        votes[missing, tree.predict(x[missing])] += 1
eligible = votes.sum(1)
covered = eligible > 0
print(
    "expected votes",
    round(trees * (1 - 1 / n) ** n, 1),
    "observed",
    round(eligible.mean(), 1),
)
print(
    "coverage",
    covered.mean(),
    "OOB accuracy",
    round((votes[covered].argmax(1) == y[covered]).mean(), 3),
)
assert np.all(eligible <= trees) and covered.any()
