"""Exercise 19 · Choose the first branch of a decision tree

Implement split_gini(xs, ys) for equally long nonempty lists of small finite feature values and binary labels. Try midpoints between consecutive distinct sorted feature values. Return (threshold, weighted_child_gini) for the minimum impurity. Choose the smaller threshold on ties. If no split exists, return None. Compare the children using their sample sizes.

Hint — The binary Gini value is 2p(1 − p), where p is the fraction of ones. Multiply by the child’s share of samples before adding.
"""


class PendingExercise(Exception):
    pass


def split_gini(xs, ys):
    raise PendingExercise  # Replace this line with your implementation.


def check(fn):
    assert fn([5, 5], [0, 1]) is None, "Identical values cannot be separated."
    assert fn([3, 1, 2, 4], [1, 0, 0, 1]) == (2.5, 0.0)
    cut, loss = fn([0, 1, 2], [0, 1, 0])
    assert cut == 0.5 and abs(loss - 1 / 3) < 1e-10, (
        "Account for the two rows in the impure child."
    )
    cut, loss = fn([1, 1, 1, 2, 3], [1, 0, 1, 0, 0])
    assert cut == 1.5 and abs(loss - 4 / 15) < 1e-10
    assert fn([4, 2, 8], [1, 1, 1]) == (3.0, 0.0)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(split_gini)
    except PendingExercise:
        print("Pending. Implement split_gini and run again.")
    else:
        print("Checks passed for split_gini. Add one test of your own.")
