# What can an identity connection guarantee?

A deep vision model needs repeated transformations while retaining useful information from early layers. A residual block writes its output as `y = x + F(x)`. The branch learns a correction to a value already present. Setting the branch to zero leaves the input unchanged. This makes the identity mapping easy to express when the shapes match.

Backpropagation through addition mirrors that structure. Let `g` be the derivative of a final loss with respect to y. The derivative arriving at x is `g + J_F(x)ᵀg`, where the Jacobian contains the local derivatives of the branch outputs with respect to its inputs. One contribution travels directly through the addition. A second can reinforce, rotate or cancel it.

This distinction matters when interpreting residual networks. An identity path offers a route for gradients. The sum of all routes still determines the actual gradient. The magnitude can grow or shrink depending on the branch, depth and directions that matter to the final loss.

## Multiply four scalar blocks by hand

Consider a scalar branch `F(x) = ax` with a common coefficient across four layers. Without a skip, each layer multiplies its input by a. With a skip, it multiplies by `1 + a`. The derivative of the four-layer composition equals the fourth power of the corresponding multiplier.

| Branch a | Plain derivative | Residual derivative | Interpretation |
| --- | --- | --- | --- |
| 0 | 0 | 1 | Identity survives |
| −0.5 | 0.0625 | 0.0625 | Same final magnitude |
| −1 | 1 | 0 | Branch cancels skip |
| 0.5 | 0.0625 | 5.0625 | Contributions reinforce |

For a residual branch of −0.5 the one-step multiplier is positive 0.5. For the plain path it is negative 0.5. Four applications erase that sign difference. If you inspect only the final norm, you miss the alternating signs along the plain route. Examining individual layers can reveal the mechanism behind matching end results.

### Quick check

A residual branch has coefficient −0.25 for two consecutive blocks. What is the derivative of the final scalar output with respect to the original input?

> Each full block contributes one plus the branch coefficient. Multiply both full-block derivatives.

**0.5625**. The derivative is `0.75 × 0.75`. The two identity contributions do not add up to a constant gradient of two.

## Resolve the large ratio in the Python trace

The lab uses four independent coordinates, an eight-block chain and scalar coefficient −0.1. The final operation sums the output coordinates. That gives an upstream derivative of one in every coordinate. With no skip, the resulting input derivative is `(−0.1)⁸ = 10⁻⁸`. With the skip, `0.9⁸` gives about 0.430467.

The code uses float64 and a tight absolute tolerance so a missing small derivative cannot casually pass as zero. `autograd.grad` returns the input derivative directly. The theoretical expression combines the two modes by converting the Boolean skip flag to zero or one. This clean experiment has no learned weights, normalization or activation after the addition. Those details affect the actual Jacobian of a vision block.

## Cancel one direction and amplify another

Replace the scalar branch by a two-dimensional linear map. Choose a branch that subtracts all of the first coordinate and adds half of the second. Predict the derivative vector after three residual blocks.

```python
import torch

x = torch.tensor([2., 3.], requires_grad=True)
branch = torch.diag(torch.tensor([-1., .5]))
h = x
for _ in range(3):
    h = h + branch @ h
g, = torch.autograd.grad(h.sum(), x)
print(h.tolist(), g.tolist())
torch.testing.assert_close(h, torch.tensor([0., 10.125]))
torch.testing.assert_close(g, torch.tensor([0., 3.375]))
```

The first coordinate vanishes immediately, while the second grows by a factor of 1.5 per layer. The final gradient has a substantial norm despite losing one input direction completely. Monitoring only a single average or norm can hide such selective collapse. Try changing the loss to depend only on the first coordinate and inspect the result.

## Design a shortcut across a resolution change

A residual stage maps a tensor of shape `[B, 32, 28, 28]` to `[B, 64, 14, 14]`. Explain why adding the input directly fails. Propose a learned shortcut and count its weights without a bias. How does the direct gradient term change?

> Match both spatial resolution and channel count. Consider a one-by-one convolution with a stride.

### Worked solution

The channel and spatial dimensions differ and cannot be matched by ordinary elementwise addition. A one-by-one convolution with stride two and 64 output channels maps the 32-channel input to the target shape. Its weights contain `64 × 32 = 2048` scalars. Writing the shortcut as `P(x)` gives gradient contribution `J_P(x)ᵀg` in place of g. The shortcut can now select, combine and discard input coordinates. It no longer preserves every direction automatically.
