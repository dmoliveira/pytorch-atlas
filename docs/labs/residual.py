"""Trace the identity path of a residual block

Imagine a stack of blocks whose learned branches are initially tiny. A plain block returns F(x). A residual block returns x + F(x). The derivative of the second block includes an identity term, creating a direct path for signals and gradients when the input and output shapes match.

Use the same contractive linear branch in both networks to isolate the skip. A branch equal to −0.1 times its input makes a plain stack shrink by a factor of ten at each step. The skip stack multiplies by 0.9 instead. This example demonstrates one mechanism, without promising stable gradients for arbitrary residual weights.

What is the input derivative of the sum of the final coordinates after eight residual blocks?

Each block scales the signal by 1 − 0.1 = 0.9. Eight blocks give 0.9⁸, about 0.43047, for each coordinate of the input gradient.

Set the branch coefficient to −1. Which path now has zero gradient? What does this tell you about the identity contribution?

The residual sum is x − x, so its derivative vanishes. The plain branch alternates sign and preserves magnitude. The identity can be canceled by the learned derivative.

What should a residual architecture do when a block changes channel count?|Project the shortcut to a compatible shape|Add two incompatible tensors directly|Normalize the labels

A learned projection can change width or stride. The shortcut then carries its own Jacobian instead of an exact identity.

He et al. · Deep Residual Learning for Image Recognition (2015)|https://arxiv.org/abs/1512.03385
"""

import torch

depth = 8
coefficient = -0.1
for skip in (False, True):
    x = torch.ones(4, requires_grad=True, dtype=torch.float64)
    h = x
    for _ in range(depth):
        branch = coefficient * h
        h = h + branch if skip else branch
    (gradient,) = torch.autograd.grad(h.sum(), x)
    predicted = (coefficient + int(skip)) ** depth
    print("skip", skip, f"gradient per coordinate {gradient[0]:.8g}")
    torch.testing.assert_close(
        gradient, torch.full_like(x, predicted), atol=1e-14, rtol=1e-10
    )
