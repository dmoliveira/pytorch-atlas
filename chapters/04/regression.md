# Can a trained line beat a calculation on paper?

An encoder reports a position in arbitrary units. You have a reference ruler and a handful of paired readings. A calibration rule should correct both a scale error and a fixed shift. Write `prediction = weight × reading + bias`. The weight gives reference units per encoder unit. The bias gives the predicted reference position at a reading of zero.

A linear layer with one input and one output can express exactly this rule. To learn its two parameters, choose a way to measure disagreement. Subtract each reference value from the corresponding prediction to get a residual. Squaring makes positive and negative misses contribute in the same direction. Averaging gives mean squared error, or MSE. Doubling one residual multiplies its contribution by four, which makes bad measurements influential.

There is an unusual opportunity in this first training problem. Least squares has a direct solution, so you can check both the implementation and the optimizer against a known target. Later networks will rarely offer such a convenient reference.

## Fit three imperfect calibration points

Suppose the encoder reads −1, 0 and 1. The ruler reads 1, 2 and 6. Because the inputs average to zero, the best intercept for squared loss is the mean reference value, 3. To see why, change the bias slightly. The derivative of MSE with respect to bias is twice the average residual. At the optimum the residuals must sum to zero.

| Reading x | Reference y | Prediction | Residual | x × residual |
| --- | --- | --- | --- | --- |
| −1 | 1 | 0.5 | −0.5 | 0.5 |
| 0 | 2 | 3 | 1 | 0 |
| 1 | 6 | 5.5 | −0.5 | −0.5 |

The derivative with respect to weight is twice the mean of `x × residual`. Setting it to zero gives `weight = Σxy / Σx² = (−1 + 6) / 2 = 2.5` on this centered grid. Both derivative columns now balance. The fitted line misses every measurement, yet no other straight line has smaller MSE. Squaring and averaging the residuals gives `(0.25 + 1 + 0.25) / 3 = 0.5`.

### Quick check

Using the fitted line, what reference position does an encoder reading of 0.4 predict?

> Multiply by the fitted slope, then restore the intercept.

**4** reference units. The change from zero is one unit. This is interpolation within the observed input range.

## Read a training loop as an experiment

`linspace` creates 32 evenly spaced readings. The added singleton dimension in `[:, None]` makes the data a batch with one feature per example. Both the model output and target have shape `[32, 1]`. If the target were a flat vector of length 32, subtraction could silently compare every prediction to every target.

The program chooses exact targets on a line. A seeded initial layer starts away from that line. Each iteration measures the full-batch loss, clears old gradients, computes the new derivatives and updates the parameters. The printed weight is very close to 2 and the bias to 1. A tiny remaining loss reflects finite optimization and arithmetic. This synthetic check verifies the training loop under ideal assumptions. Evaluating calibration on new conditions requires separate measurements.

## Expose the effect of a bad reference

Fit the three-point example directly with `torch.linalg.lstsq`. Change only the middle ruler value. Predict which fitted coefficient will remain fixed before running.

```python
import torch

x = torch.tensor([-1., 0., 1.], dtype=torch.float64)
design = torch.stack([x, torch.ones_like(x)], dim=1)
y = torch.tensor([1., 2., 6.], dtype=torch.float64)
first = torch.linalg.lstsq(design, y).solution
y[1] += 6
second = torch.linalg.lstsq(design, y).solution
print(first.tolist(), second.tolist())
torch.testing.assert_close(first, x.new_tensor([2.5, 3.]))
torch.testing.assert_close(second, x.new_tensor([2.5, 5.]))
```

The column of ones represents the intercept. Adding six to one of three targets increases its fitted coefficient by two. The altered row has `x = 0` and the design is centered, so it contributes nothing to the slope numerator. Repeat with the rightmost measurement. That change influences both coefficients.

## Diagnose an unidentifiable calibration

Every row in a collection has encoder reading 4, and the mean reference value is 11. A colleague gets weight 2 and bias 3. You get weight 1 and bias 7. Decide which model fits better and design one more measurement that would help choose between them.

> Compare the two predictions on every available input. Look for a condition under which the predictions diverge.

### Worked solution

Both models predict 11 at every observed row, so their residuals and losses match exactly. Every pair satisfying `4w + b = 11` shares that property. More repeats at 4 can refine the estimate of the mean but cannot identify the slope. Measure a substantially different input in the valid operating range, such as zero if feasible. The models predict 3 and 7 there. Use several spaced inputs in practice to reduce sensitivity to measurement noise.
