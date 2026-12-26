# What does a single gradient actually measure?

A distance sensor counts wheel rotations. One trip produced four rotations and a measured distance of 10 meters. Our simplest model predicts distance as rotations times a learned circumference. Suppose the current estimate is two meters per rotation. We can see the prediction falls two meters short. How much does a tiny change in circumference change the squared error?

The derivative answers that local question. If a scalar parameter changes by a small amount `δ`, the loss changes by approximately `δ × derivative`. Its sign tells you which way the loss rises. Its magnitude depends on both the error and the units in which you express the parameter. A large value alone gives little guidance about how far to travel.

PyTorch records operations on participating tensors when gradient tracking is enabled. Each operation knows how to translate sensitivity of its output into sensitivity of its inputs. For a scalar loss, `backward()` starts with one unit of sensitivity at the loss and visits the recorded graph in reverse. The chain rule says to multiply sensitivities along a path. When a quantity contributes along several paths, add their contributions.

## Run a forward pass and a reverse pass on paper

Break the sensor model into named intermediate values. In the last column, ask how much the final loss would change per unit change in the indicated variable at this exact point.

| Variable | Rule | Forward value | Loss derivative |
| --- | --- | --- | --- |
| Circumference w | initial guess | 2 | −16 |
| Prediction p | 4w | 8 | −4 |
| Residual r | p − 10 | −2 | −4 |
| Loss L | r² | 4 | 1 |

Read the third column downward, then the fourth upward. The slope of squaring at −2 is `2 × (−2) = −4`. Subtracting a constant has slope one. Multiplication by four scales the sensitivity by four, giving −16 at the circumference. Increasing the circumference by 0.01 should lower the loss by about 0.16. The new residual is −1.96 and the exact loss is 3.8416. The small discrepancy comes from omitting a term quadratic in the size of the change.

### Quick check

Keep the target and the four rotations. At a circumference of 3 meters, what is the signed derivative of squared error with respect to circumference?

> Find the residual first. Multiply twice that residual by the input count.

**16**. The new residual is +2. The loss is again 4, but this time increasing circumference makes the fit worse.

## Compare two independent routes to the slope

The lab changes the input to 3 and the target to 6. The leaf tensor `w` is the value we want to differentiate with respect to. At its initial value of 1 the prediction is 3, the residual is −3 and the local slope of the square is −6. Multiplication by the input gives the derivative printed in `w.grad`.

The second route samples the loss on either side of `w`. The denominator is `2 * h` because the two points lie that far apart. Detaching gives a value for the numerical check without building another differentiable computation. Double precision helps when subtracting nearby losses. Making `h` extremely small eventually causes floating-point cancellation. Try a few powers of ten and watch the agreement change.

## Follow one parameter down two paths

Two calibration runs share one circumference. The first favors a larger value, the second a smaller one. Predict which influence wins when the two squared errors have equal weight.

```python
import torch

w = torch.tensor(2., requires_grad=True)
p = w * torch.tensor([4., 2.])
p.retain_grad()
losses = (p - torch.tensor([10., 3.])).square()
losses.sum().backward()
print(p.grad.tolist(), w.grad.item())
torch.testing.assert_close(p.grad, torch.tensor([-4., 2.]))
assert w.grad.item() == -12
```

The two prediction derivatives are −4 and +2. Their contributions to the parameter are `−4 × 4 = −16` and `2 × 2 = 4`. Adding gives −12. Calling `retain_grad()` lets you inspect the intermediate prediction after the backward pass. Without it, this intermediate ordinarily has no populated `.grad` even though its derivatives were used. A mean reduction would halve both contributions.

## Find a misleading zero gradient

An engineer enforces a positive circumference by writing `w = u²` and initializing `u` to zero. The prediction is `4w` and the target is still 10. Compute the loss and the derivatives with respect to both variables. Explain why an optimizer using only the gradient could stall and suggest a repair.

> The path from the loss to the adjustable variable contains one extra multiplication by a derivative.

### Worked solution

At zero the loss is 100 and its derivative with respect to `w` is `2 × (−10) × 4 = −80`. The derivative of `w` with respect to `u` is `2u = 0`. Their product is zero. Ordinary gradient descent starts and stays at this stationary point even though nearby nonzero values improve the fit. Initialize away from zero or try a smooth positive mapping such as softplus, which has a nonzero derivative at zero. Check both the intermediate sensitivity and the leaf gradient when diagnosing a stalled run.
