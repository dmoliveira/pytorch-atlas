"""Read the last real recurrent state

Implement last_valid(states, lengths) for a floating tensor [batch, time, hidden] with time ≥ 1 and a matching vector of long lengths from zero to time on the same device. Return [batch, hidden] containing each sequence’s last unpadded state. For a zero-length sequence, return zeros. Ignore the contents of the padded cells, which may include NaN. Preserve gradients.

Index each sequence with its own time coordinate. Use a conditional instead of multiplying a possibly invalid value by a zero mask.

A length of three ends at index two. Clamping length minus one keeps empty rows in bounds until torch.where replaces their contents. Only selected real states contribute to the derivative. Reading the final allocated time step would let padding contaminate short sequences.
"""

import torch


def last_valid(states, lengths):
    rows = torch.arange(len(lengths), device=states.device)
    selected = states[rows, (lengths - 1).clamp_min(0)]
    return torch.where(lengths[:, None] > 0, selected, 0.0)


def check(fn):
    a = torch.arange(18.0).reshape(3, 3, 2)
    a[1, 1:] = torch.nan
    a[2] = torch.nan
    a.requires_grad_()
    out = fn(a, torch.tensor([3, 1, 0]))
    torch.testing.assert_close(out, torch.tensor([[4.0, 5.0], [6.0, 7.0], [0.0, 0.0]]))
    gradient = torch.autograd.grad(out.sum(), a)[0]
    expected = torch.zeros_like(a)
    expected[0, 2] = 1
    expected[1, 0] = 1
    torch.testing.assert_close(
        gradient,
        expected,
        msg="Only one real state per nonempty row may get a gradient.",
    )
    torch.testing.assert_close(
        fn(torch.ones(1, 1, 3), torch.tensor([1])), torch.ones(1, 3)
    )


if __name__ == "__main__":
    check(last_valid)
    print("Reference checks passed for last_valid.")
