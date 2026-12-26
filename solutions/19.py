"""Choose the first branch of a decision tree

Implement split_gini(xs, ys) for equally long nonempty lists of small finite feature values and binary labels. Try midpoints between consecutive distinct sorted feature values. Return (threshold, weighted_child_gini) for the minimum impurity. Choose the smaller threshold on ties. If no split exists, return None. Compare the children using their sample sizes.

The binary Gini value is 2p(1 − p), where p is the fraction of ones. Multiply by the child’s share of samples before adding.

Trying adjacent distinct values covers every attainable partition without splitting identical inputs. The parent impurity is fixed, so minimizing the weighted child score maximizes the gain. This direct implementation recomputes both children. Sorting once and updating prefix counts makes a faster version.
"""


def split_gini(xs, ys):
    from fractions import Fraction

    values = sorted(set(xs))
    if len(values) < 2:
        return None

    def score(group):
        p = Fraction(sum(group), len(group))
        return len(group) * 2 * p * (1 - p)

    options = []
    for a, b in zip(values, values[1:]):
        cut = (a + b) / 2
        left = [y for x, y in zip(xs, ys) if x <= cut]
        right = [y for x, y in zip(xs, ys) if x > cut]
        options.append(((score(left) + score(right)) / len(ys), cut))
    impurity, cut = min(options)
    return cut, float(impurity)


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
    check(split_gini)
    print("Reference checks passed for split_gini.")
