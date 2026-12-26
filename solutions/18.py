"""Repair an empty cluster in Lloyd’s algorithm

Perform one assignment and update step for 1D k-means. Input points and centers are nonempty one-dimensional floating NumPy arrays. Return the integer assignment vector using the old centers and the updated center vector. On a tie choose the lower center index. If a cluster has no members, keep its old center. Do not modify the inputs.

Form the pairwise distances by giving points and centers different singleton axes. An empty slice has no well-defined mean.

Every coordinate update must use the same frozen assignment. Otherwise the result depends on loop order. Retaining an empty center gives a deterministic policy for this exercise. On a larger dataset, measuring how often this happens may motivate a separate reseeding policy.
"""

import numpy as np


def step(points, centers):
    labels = np.abs(points[:, None] - centers[None, :]).argmin(axis=1)
    updated = centers.copy()
    for i in range(len(centers)):
        members = points[labels == i]
        if members.size:
            updated[i] = members.mean()
    return labels, updated


def check(fn):
    x = np.array([0.0, 2.0, 4.0, 10.0])
    c = np.array([0.0, 4.0, 10.0, 33.0])
    labels, updated = fn(x, c)
    np.testing.assert_array_equal(
        labels, [0, 0, 1, 2], err_msg="Resolve ties at the smaller index."
    )
    assert np.issubdtype(labels.dtype, np.integer)
    np.testing.assert_allclose(updated, [1.0, 4.0, 10.0, 33.0])
    np.testing.assert_array_equal(c, [0.0, 4.0, 10.0, 33.0])
    np.testing.assert_array_equal(x, [0.0, 2.0, 4.0, 10.0])
    labels, updated = fn(np.array([1.0, 3.0, 8.0]), np.array([5.0, 5.0]))
    np.testing.assert_array_equal(labels, [0, 0, 0])
    np.testing.assert_allclose(updated, [4.0, 5.0])
    labels, updated = fn(np.array([-5.0, 3.0, 8.0]), np.array([8.0, 0.0]))
    np.testing.assert_allclose(updated, [8.0, -1.0])


if __name__ == "__main__":
    check(step)
    print("Reference checks passed for step.")
