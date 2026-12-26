"""Exercise 12 · Compare experiments by seed

Implement paired_gain(baseline, candidate) for two dictionaries mapping random seed to validation error. A positive gain means the candidate reduced error. Return the mean gain and its estimated standard error using the sample variance of the paired differences. Reject unmatched keys or fewer than two pairs with ValueError. The insertion orders may differ.

Hint — Form one baseline minus candidate difference for each seed. statistics.stdev uses the sample variance correction. Divide by the square root of the number of pairs.
"""

import math


class PendingExercise(Exception):
    pass


def paired_gain(baseline, candidate):
    raise PendingExercise  # Replace this line with your implementation.


def check(fn):
    mean, se = fn({1: 4, 2: 12, 3: 8}, {3: 7, 1: 3, 2: 11})
    assert math.isclose(mean, 1.0) and abs(se) < 1e-10, (
        "Pair by seed, even if logs arrived in a different order."
    )
    mean, se = fn({7: 10, 9: 10}, {9: 11, 7: 9})
    assert abs(mean) < 1e-10 and math.isclose(se, 1.0), (
        "Use sample spread divided by square root of n."
    )
    assert fn({1: 1, 2: 1}, {1: 4, 2: 4})[0] == -3
    for a, b in [({0: 2}, {0: 1}), ({0: 2, 1: 1}, {1: 1, 2: 2}), ({}, {})]:
        try:
            fn(a, b)
        except ValueError:
            continue
        raise AssertionError("Reject unmatched seeds and single-pair runs.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(paired_gain)
    except PendingExercise:
        print("Pending. Implement paired_gain and run again.")
    else:
        print("Checks passed for paired_gain. Add one test of your own.")
