"""Find a conservative calibration radius

Given a list of nonnegative residual magnitudes and an integer coverage percentage from 1 through 99, compute the split-conformal radius. Use the one-based rank ceil((n + 1) × coverage / 100). Return positive infinity if it lies beyond the observations. Leave the input untouched. Reject an invalid percentage with ValueError.

Use integer ceiling division to avoid a floating-point boundary. Sorted index zero holds the first order statistic.

Including the extra future example produces the n + 1 correction. If the required rank exceeds n, even the largest observed error cannot provide the conservative rule. With exchangeable calibration and new examples, coverage is marginal and may vary sharply across subgroups.
"""

import math


def radius(errors, coverage):
    if type(coverage) is not int or not 1 <= coverage <= 99:
        raise ValueError("Use a whole percentage from 1 to 99")
    rank = ((len(errors) + 1) * coverage + 99) // 100
    return sorted(errors)[rank - 1] if rank <= len(errors) else math.inf


def check(fn):
    errors = [8.0, 2.0, 4.0, 1.0]
    assert fn(errors, 60) == 4.0, "Rank three refers to index two."
    assert fn(errors, 61) == 8.0
    assert fn(errors, 81) == math.inf
    assert errors == [8.0, 2.0, 4.0, 1.0]
    assert fn([], 50) == math.inf
    assert fn(list(range(1, 100)), 29) == 29
    assert fn([1.0, 1.0, 1.0, 1.0], 80) == 1.0
    for bad in (0, 100, 37.5):
        try:
            fn(errors, bad)
        except ValueError:
            continue
        raise AssertionError("Expected a whole percentage from 1 to 99.")


if __name__ == "__main__":
    check(radius)
    print("Reference checks passed for radius.")
