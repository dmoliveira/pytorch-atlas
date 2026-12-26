"""Unroll a circle with a feature map

Two concentric rings frustrate a linear classifier. Lift each point [x, y] into [x², √2 xy, y²]. A plane in this new space can threshold the squared radius. The inner product between two lifted points equals the square of their original inner product.

That identity is the kernel trick. A polynomial kernel with degree two, scale one and offset zero gives the same Gram matrix as the explicit features. Compare scores on the same test rows and allow for numerical solver tolerances. The kernel avoids materializing the feature map but a full Gram matrix can still cost quadratic memory.

Which vector in the three-dimensional feature space computes squared radius by a dot product?

Weights [1, 0, 1] select x² + y². A threshold on this linear score produces a circular boundary in the original coordinates.

Remove the square root of two from the middle coordinate. Is radius still representable? Does the kernel identity still hold?

Weights [1, 0, 1] still return x² + y². The cross term in the inner product now has coefficient one where the expanded square requires two. The identity fails even if the rings remain easy to separate.

What does a degree-two homogeneous polynomial kernel return here?|The squared dot product|Squared Euclidean distance|The dot product of squared lengths

Expanding (x₁x₂ + y₁y₂)² yields the same three terms as the lifted inner product.

scikit-learn · Support vector machines and kernels|https://scikit-learn.org/stable/modules/svm.html
"""

import numpy as np
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def lift(x):
    a, b = x.T
    return np.column_stack([a * a, np.sqrt(2) * a * b, b * b])


points, labels = make_circles(n_samples=200, factor=0.42, noise=0.05, random_state=9)
x, test, y, truth = train_test_split(points, labels, random_state=1, stratify=labels)
np.testing.assert_allclose(lift(x) @ lift(test).T, (x @ test.T) ** 2, atol=1e-12)
linear = SVC(kernel="linear").fit(x, y)
explicit = SVC(kernel="linear", tol=1e-8).fit(lift(x), y)
implicit = SVC(kernel="poly", degree=2, gamma=1, coef0=0, tol=1e-8).fit(x, y)
print(
    "linear",
    linear.score(test, truth),
    "lifted",
    explicit.score(lift(test), truth),
    "kernel",
    implicit.score(test, truth),
)
np.testing.assert_allclose(
    explicit.decision_function(lift(test)), implicit.decision_function(test), atol=1e-5
)
