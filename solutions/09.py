"""Combine causal attention and padding

Write masked_weights(scores, lengths). scores is a finite floating tensor [B, T, T] with queries on rows. lengths is a long tensor [B] on the same device, between 0 and T. Each valid query may attend only to real keys up to and including itself. Return probabilities of the same shape. Padded query rows must be all zeros. Keep gradients finite even for an empty sequence.

Construct the allowed cells with position comparisons. Before the softmax, treat rows with no allowed keys separately. The softmax of all negative infinity is undefined.

Use a triangle for causality and a per-batch query mask for length. For a valid query, all earlier positions are necessarily real keys. Applying softmax to a safe temporary row and then zeroing that row prevents invalid values in both passes.
"""

import torch


def masked_weights(scores, lengths):
    t = scores.size(1)
    p = torch.arange(t, device=scores.device)
    valid = p[None, :, None] < lengths[:, None, None]
    future = p[None, :] > p[:, None]
    masked = scores.masked_fill(future, -torch.inf)
    safe = torch.where(valid, masked, 0.0)
    return safe.softmax(-1) * valid


def check(fn):
    scores = torch.zeros(3, 3, 3, dtype=torch.float64, requires_grad=True)
    lengths = torch.tensor([3, 2, 0])
    weights = fn(scores, lengths)
    expected = scores.new_tensor([[1, 0, 0], [0.5, 0.5, 0], [1 / 3, 1 / 3, 1 / 3]])
    torch.testing.assert_close(weights[0], expected)
    torch.testing.assert_close(weights[1, :2], expected[:2])
    assert weights[1, 2].eq(0).all() and weights[2].eq(0).all(), (
        "Padded queries should have zero total mass."
    )
    gradient = torch.autograd.grad(weights[:, :, 0].sum(), scores)[0]
    assert torch.isfinite(gradient).all() and gradient[0, 1, 1] < 0
    tilted = torch.tensor([[[0.0, 999.0], [0.0, 3.0]]])
    actual = fn(tilted, torch.tensor([2]))
    torch.testing.assert_close(actual[0, 1], tilted[0, 1].softmax(0))
    assert actual[0, 0, 0] == 1


if __name__ == "__main__":
    check(masked_weights)
    print("Reference checks passed for masked_weights.")
