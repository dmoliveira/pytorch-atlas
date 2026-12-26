"""Exercise 02 · Stabilize the log of a probability

Write log_probs(scores) for a two-dimensional floating tensor of logits. Return the log probability of each class in each row. Use elementary tensor operations without softmax, log_softmax or logsumexp. Preserve autograd even when scores are near 10,000.

Hint — Subtract the largest score in each row before exponentiating. Compute the logarithm of the denominator before doing any division.
"""

import torch


class PendingExercise(Exception):
    pass


def log_probs(scores):
    raise PendingExercise  # Replace this line with your implementation.


def check(fn):
    x = torch.tensor(
        [[10000.0, 9999.0, -10000.0], [-9800.0, -9800.0, -9800.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    got = fn(x)
    assert torch.isfinite(got).all(), "One extreme value overflowed or became log(0)."
    torch.testing.assert_close(got, x.log_softmax(1))
    torch.testing.assert_close(fn(x - 20000), got)
    grad = torch.autograd.grad(-got[0, 1], x)[0]
    target = torch.zeros_like(x)
    target[0] = x.detach()[0].softmax(0) - x.new_tensor([0, 1, 0])
    torch.testing.assert_close(grad, target)
    torch.testing.assert_close(fn(torch.ones(2, 1)), torch.zeros(2, 1))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(log_probs)
    except PendingExercise:
        print("Pending. Implement log_probs and run again.")
    else:
        print("Checks passed for log_probs. Add one test of your own.")
