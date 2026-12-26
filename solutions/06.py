"""Find an edge without a convolution layer

Implement valid_xcorr(image, kernel) for a two-dimensional floating image and a rectangular filter no larger than the image. Compute stride-one cross-correlation with no padding or kernel flip. Return a 2D tensor. Use slicing or unfold and elementary arithmetic. Preserve gradients to both arguments.

For a filter of height h and width w, unfolding axis 0 over h and then axis 1 over w places each window on the last two axes.

The window at output (r, c) starts at input (r, c). Multiplication broadcasts the kernel over all window positions. Summing only the last two axes preserves the output coordinates. An asymmetric filter detects an accidental 180-degree rotation.
"""

import torch


def valid_xcorr(image, kernel):
    h, w = kernel.shape
    windows = image.unfold(0, h, 1).unfold(1, w, 1)
    return (windows * kernel).sum((-2, -1))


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
    check(valid_xcorr)
    print("Reference checks passed for valid_xcorr.")
