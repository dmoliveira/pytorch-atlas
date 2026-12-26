"""Exercise 05 · Choose a cost-sensitive threshold

A false alarm costs 1 and a missed event costs 4. Given equally long nonempty lists of validation probabilities in [0, 1] and binary labels, return the best pair (threshold, total_cost). Predict 1 when a score is at least the threshold. Evaluate every unique score and 1.01, which predicts no positives. Break ties in favor of the highest threshold.

Hint — Scores that are equal must switch class together. Give each candidate a sorting key with its cost first and the negative threshold second.
"""


class PendingExercise(Exception):
    pass


def best_cut(scores, labels):
    raise PendingExercise  # Replace this line with your implementation.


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
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(best_cut)
    except PendingExercise:
        print("Pending. Implement best_cut and run again.")
    else:
        print("Checks passed for best_cut. Add one test of your own.")
