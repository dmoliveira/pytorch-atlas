"""Choose a cost-sensitive threshold

A false alarm costs 1 and a missed event costs 4. Given equally long nonempty lists of validation probabilities in [0, 1] and binary labels, return the best pair (threshold, total_cost). Predict 1 when a score is at least the threshold. Evaluate every unique score and 1.01, which predicts no positives. Break ties in favor of the highest threshold.

Scores that are equal must switch class together. Give each candidate a sorting key with its cost first and the negative threshold second.

Between adjacent scores the decisions never change. Trying the scores themselves includes the all-positive case. Adding 1.01 covers the all-negative case. This direct enumeration is quadratic in the worst case. A sorted sweep can update both counts more efficiently. Freeze the threshold before evaluating on new test data.
"""


def best_cut(scores, labels):
    def cost(t):
        return sum(4 if y else 1 for p, y in zip(scores, labels) if (p >= t) != bool(y))

    thresholds = set(scores) | {1.01}
    selected = min(thresholds, key=lambda t: (cost(t), -t))
    return selected, cost(selected)


def check(fn):
    assert fn([0.9, 0.5, 0.3, 0.1], [0, 0, 1, 0]) == (0.3, 2), (
        "One missed event costs four alarms."
    )
    assert fn([0.7, 0.7], [1, 0]) == (0.7, 1), "Equal scores share a prediction."
    assert fn([1.0, 0.6], [0, 0]) == (1.01, 0)
    assert fn([0.9, 0.8, 0.7, 0.6, 0.2], [0, 0, 0, 0, 1]) == (1.01, 4), (
        "Prefer a higher threshold on ties."
    )
    assert fn([0.0, 0.0], [1, 1]) == (0.0, 0)


if __name__ == "__main__":
    check(best_cut)
    print("Reference checks passed for best_cut.")
