"""Exercise 14 · Train a smoothed name generator

Write next_probs(names, alphabet, alpha). The first symbol in the alphabet is a reserved start and stop token. For every name add that token to both ends, count adjacent pairs, then add positive alpha to every possible transition. Return a float64 CPU tensor with source characters on rows and next characters on columns in alphabet order. Names use only nonreserved symbols.

Hint — A name of length n has n + 1 transitions after padding. An empty name contributes a direct boundary-to-boundary transition.
"""

import torch


class PendingExercise(Exception):
    pass


def next_probs(names, alphabet, alpha):
    raise PendingExercise  # Replace this line with your implementation.


def check(fn):
    p = fn(["ab", "aa"], ".ab", 1.0)
    target = torch.tensor(
        [[1 / 5, 3 / 5, 1 / 5], [1 / 3, 1 / 3, 1 / 3], [1 / 2, 1 / 4, 1 / 4]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(
        p, target, msg="Count both boundary edges and normalize each row separately."
    )
    q = fn([""], "#z", 0.5)
    torch.testing.assert_close(
        q, torch.tensor([[0.75, 0.25], [0.5, 0.5]], dtype=torch.float64)
    )
    unseen = fn([], "|ba", 0.2)
    torch.testing.assert_close(unseen, torch.full((3, 3), 1 / 3, dtype=torch.float64))
    repeated = fn(["bbb"], "|ab", 1.0)
    assert abs(repeated[2, 2].item() - 0.5) < 1e-10, "Count overlapping adjacent pairs."


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(next_probs)
    except PendingExercise:
        print("Pending. Implement next_probs and run again.")
    else:
        print("Checks passed for next_probs. Add one test of your own.")
