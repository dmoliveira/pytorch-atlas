# Why can a confident discriminator leave the generator stuck?

A generator produces a sample. A discriminator maps it to a real-valued score `s`, called a logit. The sigmoid `D = 1 / (1 + exp(−s))` converts this to a number between zero and one. A large negative score means the discriminator judges the sample to be very unlikely to come from the training distribution.

During the generator step we want the score of a generated sample to rise. There is more than one objective with that preference. The original minimax generator minimizes `log(1 − D)`. A commonly used non-saturating alternative minimizes `−log D`. Both decrease as the discriminator becomes more convinced by the sample. Their slopes can differ by orders of magnitude.

The slope tells us how strongly a small change in the discriminator score affects the loss. It supplies one factor in the gradient through the discriminator and back into the generator. Looking at that factor in isolation helps identify a training problem before adding image data, deep architectures or the dynamics of two optimizers.

## Differentiate both choices in probability space

Use the sigmoid derivative `dD/ds = D(1 − D)`. For the minimax loss, multiplication by `−1 / (1 − D)` leaves `−D`. For the other objective, multiplication by `−1 / D` leaves `D − 1`. Both signs are negative, so descending the loss would increase a directly adjustable score.

| D for a generated sample | Minimax derivative | Non-saturating derivative | Larger magnitude |
| --- | --- | --- | --- |
| 0.01 | −0.01 | −0.99 | Non-saturating |
| 0.50 | −0.50 | −0.50 | Tie |
| 0.99 | −0.99 | −0.01 | Minimax |

The first row is particularly relevant early in training. The discriminator already has high confidence and each poor sample receives very little score gradient from the minimax objective. For the same sample the non-saturating derivative is 99 times as large.

### Quick check

For a sample with `D = 0.2`, how many times larger is the magnitude of the non-saturating derivative than the minimax one?

> Divide `1 − D` by `D`. Both quantities are positive in this ratio.

**4**. The magnitude changes from 0.2 to 0.8. The sign stays the same.

## Translate the logarithms into stable PyTorch expressions

The function `softplus(s)` evaluates `log(1 + exp(s))` using a numerically stable implementation. Rearranging the logarithms gives `−softplus(s)` for the first objective and `softplus(−s)` for the second. This avoids explicitly taking the logarithm of a probability that might round to zero.

In the lab the five entries of `s` are independent variables. Summing each loss vector lets `torch.autograd.grad` use a scalar output while preserving the separate derivative for every entry. A mean would divide the reported slopes by five. Both assertions compare against the algebraic formulas derived above.

At −10, the minimax derivative is about −0.00005 while the alternative is about −0.99995. At +10 their roles reverse. The computation measures local sensitivity to the logit. It leaves out the rest of the network’s derivative.

## Put a flat function between the score and the generator

Consider a deliberately simple discriminator `s = w x − 10` and treat the scalar generated value `x` as the trainable parameter. Use the same initial score every time while changing the local slope of the discriminator.

```python
import torch
from torch.nn.functional import softplus

x = torch.zeros(3, requires_grad=True)
w = torch.tensor([0., 0.1, -2.])
s = w * x - 10
loss = softplus(-s).sum()
ds, dx = torch.autograd.grad(loss, (s, x))
print(ds, dx)
torch.testing.assert_close(dx, ds * w)
assert dx[0] == 0 and dx[1] < 0 and dx[2] > 0
```

All three scores have a useful non-saturating derivative close to negative one. The first generated value gets no gradient, the second a small negative one and the third a positive one. A gradient diagnosis has to include the discriminator’s local slope and the generator’s own parameterization. Logging one scalar loss can hide all three cases.

## Diagnose cancellation in a batch

Two samples depend on the same generator parameter `θ`. Their logits are `θ − 4` and `−θ − 4`. At `θ = 0` find the derivative of their mean non-saturating loss. Would increasing the learning rate fix the initial update?

> Compute each logit derivative with respect to the shared parameter before averaging.

### Worked solution

Both logits equal −4, so both loss derivatives with respect to their logits are approximately −0.982. Multiplication by the logit slopes +1 and −1 gives opposite parameter gradients. Their mean is exactly zero. Increasing a finite learning rate still multiplies a zero gradient. Inspect per-sample gradients and whether the generator has enough independent parameters to move both scores in useful directions.
