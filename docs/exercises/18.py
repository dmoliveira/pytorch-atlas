"""Exercise 18 · Repair an empty cluster in Lloyd’s algorithm

Perform one assignment and update step for 1D k-means. Input points and centers are nonempty one-dimensional floating NumPy arrays. Return the integer assignment vector using the old centers and the updated center vector. On a tie choose the lower center index. If a cluster has no members, keep its old center. Do not modify the inputs.

Hint — Form the pairwise distances by giving points and centers different singleton axes. An empty slice has no well-defined mean.
"""

import numpy as np


class PendingExercise(Exception):
    pass


def step(points, centers):
    raise PendingExercise  # Replace this line with your implementation.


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
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(step)
    except PendingExercise:
        print("Pending. Implement step and run again.")
    else:
        print("Checks passed for step. Add one test of your own.")
