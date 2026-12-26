"""Derive a minibatch backward pass

Replace the scalar edges with blocks of derivatives. A batch of row vectors X goes through tanh(XW + b). For squared error, every output pushes back a residual scaled by two divided by the number of output elements. The tanh derivative can be recovered from its output a as 1 − a².

Write the preactivation gradient as a matrix D with the same shape as the predictions. The weight gradient XᵀD contracts the sample axis. A shared bias appears in every row, so its backward operation sums the rows of D. Check all three gradients against a separate PyTorch computation.

Three rows each produce two outputs. Should the derivative of the mean squared error divide by three or six?

Divide by six. The loss averages the squares of six scalar errors, even though there are only three input examples.

Repeat each input and target twice along the batch axis. Compare the weight gradient and the first input gradient to their original values.

The mean denominator doubles. Each input copy receives half the original row gradient. Each training example also contributes twice to the weight gradient, leaving that sum unchanged.

Which axis disappears when differentiating the shared bias?|Batch|Output features|Input features only

The same bias vector is broadcast across rows. Every row adds to that vector's derivative.

Rumelhart, Hinton & Williams · Learning representations by back-propagating errors (1986)|https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf
"""

import torch

torch.manual_seed(14)
x = torch.randn(3, 4, requires_grad=True)
w = torch.randn(4, 2, requires_grad=True)
b = torch.randn(2, requires_grad=True)
target = torch.randn(3, 2)
a = (x @ w + b).tanh()
loss = (a - target).square().mean()
with torch.no_grad():
    d = 2 * (a - target) / a.numel() * (1 - a.square())
    manual = d @ w.T, x.T @ d, d.sum(0)
for label, expected, actual in zip(
    ("X", "W", "b"), manual, torch.autograd.grad(loss, (x, w, b))
):
    print(
        label, list(actual.shape), "max error", f"{(expected - actual).abs().max():.2g}"
    )
    torch.testing.assert_close(actual, expected)
