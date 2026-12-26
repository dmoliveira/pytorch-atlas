"""Exercise 27 · Take a deterministic denoising step

Write move(x_t, eps_hat, current, previous) for a deterministic DDIM step with no clipping. x_t and the predicted noise have identical shapes. The scalar cumulative signal fractions obey 0 < current ≤ previous ≤ 1. Return the predicted clean sample and the sample at the earlier time. Reject an invalid schedule with ValueError. Introduce no fresh noise.

Hint — Solve x_t = √current × x_clean + √(1 − current) × eps_hat. Recombine the recovered clean estimate and the same noise using previous.
"""

import torch


class PendingExercise(Exception):
    pass


def move(x_t, eps_hat, current, previous):
    raise PendingExercise  # Replace this line with your implementation.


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
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(move)
    except PendingExercise:
        print("Pending. Implement move and run again.")
    else:
        print("Checks passed for move. Add one test of your own.")
