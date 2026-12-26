"""Meet the support vectors

Many lines can separate two groups of observations. A linear support vector machine penalizes a large weight norm while charging for examples whose signed scores fall below one. The two parallel score contours +1 and −1 are separated by 2 divided by the norm of the weight vector.

Add a positive point close to the negative cluster. Compare two values of C, the cost of violating a margin. Read both the number of support vectors and the total hinge loss. A point can be correctly classified yet still violate the unit margin.

If the signed score of a point is 0.4, is it classified correctly and how much hinge loss does it incur?

The sign is correct because 0.4 is positive. The point is inside the unit margin, so hinge loss is 1 − 0.4 = 0.6.

Multiply both the fitted weights and the intercept by three at prediction time. What changes for a fixed input?

The sign and geometric distance to the decision boundary stay the same. Raw scores triple. The score contours at ±1 move closer to the boundary so the hinge penalties change. The rescaled parameters need not minimize the SVM objective.

What is the hinge loss at signed score −0.5?|1.5|0.5|0

The penalty is max(0, 1 − signed score). Misclassified points have signed score below zero and cost more than one.

Cortes & Vapnik · Support-Vector Networks (1995)|https://homepages.math.uic.edu/~lreyzin/papers/cortes95.pdf
"""

import numpy as np
from sklearn.svm import SVC

x = np.array([[-3, 1], [-2, -1], [-2, 1], [2, -1], [2, 1], [3, 0], [-1.4, 0]])
y = np.array([-1, -1, -1, 1, 1, 1, 1])
losses = []
for cost in (0.05, 20.0):
    model = SVC(kernel="linear", C=cost, tol=1e-8).fit(x, y)
    w = model.coef_[0]
    signed = y * model.decision_function(x)
    loss = np.maximum(0, 1 - signed).sum()
    losses.append(loss)
    print(f"C={cost:g}   width={2 / np.linalg.norm(w):.3f}   hinge={loss:.3f}")
    print("support rows", sorted(model.support_.tolist()))
    np.testing.assert_allclose(signed, y * (x @ w + model.intercept_[0]), atol=1e-7)
assert losses[1] <= losses[0] + 1e-5
