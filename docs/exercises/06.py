"""Exercise 06 · Find an edge without a convolution layer

Implement valid_xcorr(image, kernel) for a two-dimensional floating image and a rectangular filter no larger than the image. Compute stride-one cross-correlation with no padding or kernel flip. Return a 2D tensor. Use slicing or unfold and elementary arithmetic. Preserve gradients to both arguments.

Hint — For a filter of height h and width w, unfolding axis 0 over h and then axis 1 over w places each window on the last two axes.
"""

import torch


class PendingExercise(Exception):
    pass


def valid_xcorr(image, kernel):
    raise PendingExercise  # Replace this line with your implementation.


def check(fn):
    x = torch.tensor([[1.0, 1.0, 4.0, 2.0], [1.0, 2.0, 5.0, 3.0]], requires_grad=True)
    k = torch.tensor([[-1.0, 0.0, 1.0]], requires_grad=True)
    y = fn(x, k)
    torch.testing.assert_close(
        y, torch.tensor([[3.0, 1.0], [4.0, 1.0]]), msg="Keep the sign of a rising edge."
    )
    dx, dk = torch.autograd.grad(y.sum(), (x, k))
    torch.testing.assert_close(dx, torch.tensor([[-1.0, -1.0, 1.0, 1.0]]).repeat(2, 1))
    torch.testing.assert_close(dk, torch.tensor([[5.0, 12.0, 14.0]]))
    torch.testing.assert_close(fn(x, torch.ones_like(x)), torch.tensor([[19.0]]))
    tall = torch.tensor([[1.0], [-1.0]])
    torch.testing.assert_close(fn(x, tall), torch.tensor([[0.0, -1.0, -1.0, -1.0]]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(valid_xcorr)
    except PendingExercise:
        print("Pending. Implement valid_xcorr and run again.")
    else:
        print("Checks passed for valid_xcorr. Add one test of your own.")
