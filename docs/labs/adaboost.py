"""Reweight the mistakes of a weak learner

AdaBoost fits a sequence of weak classifiers to different weightings of the same observations. Give a learner with weighted error e a vote of half the log odds of being correct. Add its signed predictions to a running score and upweight its mistakes for the next round.

For binary labels −1 and +1, the exponential update shrinks correctly classified weights by exp(−vote) and enlarges incorrect ones by exp(vote). Normalize to a probability distribution. With the exact vote and a nondegenerate learner, the current mistakes now carry half the total weight.

A stump misses two of eight equally weighted labels. What is its vote, and what fraction of the next round’s weight will those two labels share?

The error is 1/4, so the vote is log(3) / 2, about 0.5493. After reweighting, the two mistakes have half the total mass.

Compute the update when the error is one half. Why is a perfectly accurate stump handled separately?

At one half the vote is zero and weights stay fixed. At zero the log odds diverge. A practical loop stops when a learner is perfect or explicitly bounds its vote to keep arithmetic finite.

Which observations get a larger relative weight in the next round?|Those the current stump misclassified|All positives regardless of predictions|Those already far from the decision boundary

For a positive vote, multiplying by exp(vote) increases a mistake’s weight relative to a correct prediction.

Freund & Schapire · A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting (1997)|https://cseweb.ucsd.edu/~yfreund/papers/adaboost.pdf
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier

x = np.arange(8)[:, None]
y = np.array([-1, -1, 1, 1, -1, -1, 1, 1])
weights = np.ones(8) / 8
score = np.zeros(8)
for t in range(6):
    stump = DecisionTreeClassifier(max_depth=1, random_state=t)
    pred = stump.fit(x, y, sample_weight=weights).predict(x)
    missed = pred != y
    error = weights[missed].sum()
    if not 0 < error < 0.5:
        break
    vote = 0.5 * np.log((1 - error) / error)
    score += vote * pred
    weights *= np.exp(-vote * y * pred)
    weights /= weights.sum()
    print(
        t,
        f"error {error:.3f}   vote {vote:.3f}   old mistakes now {weights[missed].sum():.3f}",
    )
    np.testing.assert_allclose(weights[missed].sum(), 0.5)
print("ensemble signs", np.sign(score).astype(int))
