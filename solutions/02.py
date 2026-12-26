"""Stabilize the log of a probability

Write log_probs(scores) for a two-dimensional floating tensor of logits. Return the log probability of each class in each row. Use elementary tensor operations without softmax, log_softmax or logsumexp. Preserve autograd even when scores are near 10,000.

Subtract the largest score in each row before exponentiating. Compute the logarithm of the denominator before doing any division.

Subtracting the same constant from a row preserves its probabilities. The largest shifted term contributes exp(0) = 1. Taking the log of the sum and subtracting it from each shifted logit avoids ever taking the log of a probability rounded to zero.
"""

import torch


def log_probs(scores):
    shifted = scores - scores.amax(dim=1, keepdim=True)
    return shifted - shifted.exp().sum(dim=1, keepdim=True).log()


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
    check(log_probs)
    print("Reference checks passed for log_probs.")
