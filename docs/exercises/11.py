"""Exercise 11 · Weight uneven distributed batches

Each worker uses the mean per-row loss, and DDP will average gradients over all ranks. Implement rank_scales(counts) for a list of positive local example counts. Return the factors by which each rank should multiply its mean loss before backward to obtain the exact global per-example mean. Raise ValueError for an empty list or a nonpositive count.

Hint — A worker with n rows contributes a derivative proportional to 1/n. After reduction there is another factor of 1 divided by the number of workers.
"""

import math


class PendingExercise(Exception):
    pass


def rank_scales(counts):
    raise PendingExercise  # Replace this line with your implementation.


def check(fn):
    assert fn([7]) == [1.0]
    assert fn([5, 5, 5]) == [1.0, 1.0, 1.0]
    scales = fn([1, 3, 2])
    means = [-8.0, 4.0, 10.0]
    reduced = sum(a * b for a, b in zip(scales, means)) / 3
    assert math.isclose(reduced, 4.0), "The six-row global average is (−8 + 12 + 20)/6."
    assert fn([1, 3]) == [0.5, 1.5]
    for invalid in ([], [2, 0], [-1, 3]):
        try:
            fn(invalid)
        except ValueError:
            continue
        raise AssertionError("Reject missing and empty ranks explicitly.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(rank_scales)
    except PendingExercise:
        print("Pending. Implement rank_scales and run again.")
    else:
        print("Checks passed for rank_scales. Add one test of your own.")
