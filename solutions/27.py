"""Take a deterministic denoising step

Write move(x_t, eps_hat, current, previous) for a deterministic DDIM step with no clipping. x_t and the predicted noise have identical shapes. The scalar cumulative signal fractions obey 0 < current ≤ previous ≤ 1. Return the predicted clean sample and the sample at the earlier time. Reject an invalid schedule with ValueError. Introduce no fresh noise.

Solve x_t = √current × x_clean + √(1 − current) × eps_hat. Recombine the recovered clean estimate and the same noise using previous.

The square roots convert signal and noise fractions into amplitudes. With previous = current, reconstruction is the identity. With previous = 1, the noise term disappears. An accurate algebraic inversion with the supplied noise does not establish how well a trained network will estimate it.
"""

import torch


def move(x_t, eps_hat, current, previous):
    import math

    if not 0 < current <= previous <= 1:
        raise ValueError("Invalid cumulative signal fractions")
    clean = (x_t - math.sqrt(1 - current) * eps_hat) / math.sqrt(current)
    earlier = math.sqrt(previous) * clean + math.sqrt(1 - previous) * eps_hat
    return clean, earlier


def check(fn):
    clean = torch.tensor([[2.0, -1.0], [0.0, 1.0]], dtype=torch.float64)
    eps = torch.tensor([[1.0, 3.0], [1.0, 2.0]], dtype=torch.float64)
    x = 0.6 * clean + 0.8 * eps
    estimate, y = fn(x, eps, 0.36, 0.64)
    torch.testing.assert_close(estimate, clean)
    torch.testing.assert_close(y, 0.8 * clean + 0.6 * eps)
    torch.testing.assert_close(fn(x, eps, 0.36, 0.36)[1], x)
    torch.testing.assert_close(fn(x, eps, 0.36, 1.0)[1], clean)
    for t, s in [(0.0, 0.5), (0.5, 0.3), (0.5, 1.2)]:
        try:
            fn(x, eps, t, s)
        except ValueError:
            continue
        raise AssertionError("Check both bounds and the order of the schedule.")


if __name__ == "__main__":
    check(move)
    print("Reference checks passed for move.")
