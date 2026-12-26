"""Exercise 01 · Center a batch of sensor sequences

Given a floating tensor x of shape [batch, time, channel], subtract each sequence’s own time average for every channel. Return the same shape and dtype. Leave the input untouched and keep the result connected to autograd.

Hint — The time axis has index 1. Think about which singleton dimension would let broadcasting work for a batch of any size.
"""

import torch


class PendingExercise(Exception):
    pass


def center(x):
    raise PendingExercise  # Replace this line with your implementation.


def check(fn):
    x = torch.tensor(
        [[[1.0, 10.0], [3.0, 6.0]], [[8.0, 0.0], [6.0, 2.0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    original = x.detach().clone()
    y = fn(x)
    expected = x.new_tensor([[[-1, 2], [1, -2]], [[1, -1], [-1, 1]]])
    torch.testing.assert_close(
        y, expected, msg="Subtract a separate mean at each batch and channel."
    )
    torch.testing.assert_close(x, original)
    grad = torch.autograd.grad(y[0, 0, 0], x)[0]
    torch.testing.assert_close(grad[0, :, 0], x.new_tensor([0.5, -0.5]))
    one = torch.ones((3, 1, 5))
    torch.testing.assert_close(fn(one), torch.zeros_like(one))
    ramp = torch.arange(9.0).reshape(1, 3, 3)
    torch.testing.assert_close(fn(ramp)[:, 1], torch.zeros((1, 3)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(center)
    except PendingExercise:
        print("Pending. Implement center and run again.")
    else:
        print("Checks passed for center. Add one test of your own.")
