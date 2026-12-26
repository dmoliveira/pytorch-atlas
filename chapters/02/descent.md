# Can a falling loss hide an unstable-looking path?

Picture tuning the offset of a weighing scale against a reference mass. You read the error, adjust the knob and measure again. If the adjustment takes you past the right setting, should you stop? It depends on how much of the original error remains after you cross the target. A sequence can alternate sides on every step while making steady progress.

Gradient descent updates a parameter by subtracting the derivative of the loss multiplied by a learning rate. For a local slope of −8 and rate 0.1 the adjustment is +0.8. The slope describes the immediate neighborhood. Moving too far can take you to a region with a very different slope. A simple quadratic lets us solve for that limit exactly.

Write the desired setting as `a` and the current error as `e = w − a`. If the loss is `e²`, the derivative is `2e`. A step with rate `η` therefore gives `e_next = e − 2ηe = (1 − 2η)e`. Everything about this particular trajectory comes from one multiplier.

## Measure progress in error coordinates

Use `a = 5` and start at `w = 1`. The initial error is −4 and the loss is 16. Track the signed error and the squared loss separately.

| Rate | Multiplier | Error after step 1 | Error after step 2 | Loss after step 2 |
| --- | --- | --- | --- | --- |
| 0.2 | 0.6 | −2.4 | −1.44 | 2.0736 |
| 0.8 | −0.6 | 2.4 | −1.44 | 2.0736 |
| 1.0 | −1 | 4 | −4 | 16 |
| 1.2 | −1.4 | 5.6 | −7.84 | 61.4656 |

The first pair of runs produces identical loss curves, even though their first settings are 2.6 and 7.4. Squaring discards the sign. At a rate of 1 the error simply flips between two values. Beyond that point each step magnifies the discrepancy. For any nonzero starting error, convergence requires the absolute multiplier to be smaller than one. Solving that inequality gives `0 < η < 1` for this specific loss.

### Quick check

Use the same initial error of −4. With rate 0.375, what is the signed error after two steps?

> Apply the multiplier twice. Keep track of the sign until you have the error.

**-0.25**. Each update keeps one quarter of the preceding error. The scale reads 4.75 after the second adjustment.

## Match the Python loop to the recurrence

The loop creates a new scalar and a new optimizer for each rate. This matters for a comparison because every run must begin from the same point. The gradient buffer is cleared before differentiation. The calculation of `loss` uses the current parameter, `backward()` computes its slope and `opt.step()` applies the change.

The program appends `w.item()` after the update. For rate 0.75 and target 3, the initial error −3 becomes +1.5, so the first printed setting is 4.5. The loss tensor from that iteration still holds the value 9 from before the update. When plotting both, label your time axis carefully. Logging a pre-step loss with a post-step parameter can create an apparent discrepancy of one iteration.

## Give two parameters different curvatures

Try the same rate on two directions whose losses have very different steepness. Start both coordinates at 1. Predict which coordinate will move farther in the first update.

```python
import torch

point = torch.tensor([1., 1.], requires_grad=True)
for _ in range(3):
    loss = point[0].square() + 10 * point[1].square()
    loss.backward()
    with torch.no_grad():
        point -= 0.15 * point.grad
    point.grad = None
    print(point.detach().tolist())
torch.testing.assert_close(point, torch.tensor([0.343, -8.]))
```

The first coordinate shrinks by a factor of 0.7. The second multiplies by `1 − 0.15 × 20 = −2`, reaching −8. The total loss grows as one parameter quietly improves. The steeper direction requires a rate below 0.1 here. Try scaling that coordinate’s update down by ten. Compare the two paths, including the loss, with a single smaller global rate.

## Debug a batch-size change

A team trains on a loss averaged over eight examples. They switch to a sum to report total error and keep the same optimizer settings. Assume plain SGD without momentum, clipping or weight decay. Derive the learning rate that would preserve the original update. Would it also work for a final batch of two?

> Differentiate the sum and the mean for exactly the same examples at the same weights.

### Worked solution

The gradient of an eight-example sum is eight times the gradient of its mean. Divide the original rate by eight to recover the update. On a two-example batch, dividing by eight gives only one quarter of the desired mean-based step. Divide by the actual count for each batch, or keep the mean for training and report the detached sum separately. The stability interval changes when you rescale the objective.
