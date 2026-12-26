"""Fit the errors left by a model

Begin with a constant prediction. For half squared error, the negative derivative with respect to that prediction is target minus prediction. Fit a shallow regression tree to these residuals, add a fraction of its output and recalculate the residuals.

Unlike independently trained trees, every stage depends on the predictions from earlier stages. Watch training and validation error separately on noisy observations of a smooth curve. This is a small implementation of squared-error gradient boosting. XGBoost adds its own objective terms, regularization and engineering choices.

If the starting prediction is the training mean, what is the mean of the first residual vector?

Zero up to rounding. Subtracting a sample mean from every observation centers the residuals. This does not mean every individual residual vanishes.

Try a learning rate of 0.05 and compare validation errors after the same number of trees. What additional comparison would be fair?

A smaller rate moves less per stage. Compare at matched compute first, then tune the number of stages separately on validation rows. Use untouched observations for any final performance claim.

What target does the next tree fit here?|Current training residuals|Previous tree depths|Absolute validation errors

The residual is the negative derivative of half squared error in prediction space. Other losses generally yield different fitting targets.

Friedman · Greedy Function Approximation, A Gradient Boosting Machine (2001)|https://boosting.org/papers/Fri99.pdf
"""

import numpy as np
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(10)
x = rng.uniform(-3, 3, (200, 1))
y = np.sin(x[:, 0]) + rng.normal(0, 0.18, len(x))
cut = 140
pred = np.full_like(y, y[:cut].mean())
old = np.inf
for step in range(81):
    mse = (y - pred) ** 2
    train, valid = mse[:cut].mean(), mse[cut:].mean()
    if step in (0, 1, 5, 20, 80):
        print(f"{step:2d} trees   train {train:.4f}   validation {valid:.4f}")
    assert train <= old + 1e-10
    if step == 80:
        break
    old = train
    tree = DecisionTreeRegressor(max_depth=2, random_state=step)
    tree.fit(x[:cut], y[:cut] - pred[:cut])
    pred += 0.2 * tree.predict(x)
