"""Trace a derivative

A one-parameter model predicts 3w. For target 6 its squared error is (3w − 6)². A small change in w passes through a multiplication and then a square. The chain rule multiplies those local slopes.

At w = 1, the residual is −3. Multiply twice the residual by 3 to obtain −18. PyTorch builds a graph while evaluating the expression and propagates derivatives back to leaves. Compare its result to a central difference using two nearby function values.

What is the sign and magnitude of the derivative at w = 1? Should a small descent step raise or lower w?

The residual 3w − 6 is −3 and its slope is 3. Squaring gives a derivative of 2 × (−3) × 3 = −18. Subtracting a small multiple of a negative gradient increases w toward 2.

Repeat for w = 3. Does moving in the positive direction still help?

The gradient is +18. A small negative step now lowers the loss. Both cases point toward w = 2 after subtracting the gradient.

What does loss.backward() store on w?|The derivative of loss with respect to w|The updated weight|A prediction

Backward accumulates gradients. An optimizer performs the update separately.

PyTorch · Automatic differentiation|https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html
"""

import torch


def loss(w):
    return (3 * w - 6) ** 2


w = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
loss(w).backward()
h = 1e-5
estimate = (loss(w.detach() + h) - loss(w.detach() - h)) / (2 * h)
print(w.grad, estimate)
torch.testing.assert_close(w.grad, estimate)
