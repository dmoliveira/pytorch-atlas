"""Exercise 24 · Aggregate directed messages without a dense matrix

Write mean_messages(features, edges) for an [N, D] floating tensor of node features and a long tensor [2, E] of source and destination indices on the same device. Return the mean of incoming source features for each destination. Count every edge, including duplicates and self-loops. Return zero for an isolated node. Use O(ND + ED) storage or less and keep gradients.

Hint — Sum messages by destination into a fresh tensor. Count destination occurrences separately. Prevent a division by zero without inventing extra messages.
"""

import torch


class PendingExercise(Exception):
    pass


def mean_messages(features, edges):
    raise PendingExercise  # Replace this line with your implementation.


def check(fn):
    h = torch.tensor(
        [[2.0, 4.0], [5.0, 1.0], [8.0, 7.0], [9.0, 1.0]], requires_grad=True
    )
    e = torch.tensor([[0, 0, 2, 1], [1, 1, 1, 2]])
    out = fn(h, e)
    torch.testing.assert_close(
        out, torch.tensor([[0.0, 0.0], [4.0, 5.0], [5.0, 1.0], [0.0, 0.0]])
    )
    g = torch.autograd.grad(out[1].sum(), h)[0]
    torch.testing.assert_close(
        g, torch.tensor([[2 / 3, 2 / 3], [0.0, 0.0], [1 / 3, 1 / 3], [0.0, 0.0]])
    )
    torch.testing.assert_close(
        fn(h, torch.empty(2, 0, dtype=torch.long)), torch.zeros_like(h)
    )
    torch.testing.assert_close(fn(h, torch.arange(4).repeat(2, 1)), h)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(mean_messages)
    except PendingExercise:
        print("Pending. Implement mean_messages and run again.")
    else:
        print("Checks passed for mean_messages. Add one test of your own.")
