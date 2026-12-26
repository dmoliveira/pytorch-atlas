# Why can predicting noise get easier as the image gets noisier?

Imagine four clusters of clean points near the corners of a square. Draw a clean point and corrupt each coordinate with an independent Gaussian disturbance. A network receives the noisy point and a number describing how much noise was used. Its task is to predict the actual noise in that particular draw.

Write `y = √(1 − t) x + √t ε`, where `t` is the noise variance fraction. For `t` close to one, the observed point almost equals the disturbance. A predictor that returns its input already does well. The underlying clean point, however, is hard to identify. Accuracy at predicting noise and accuracy at recovering clean data can move in opposite directions.

Squared-error regression learns the conditional mean of the target when the model has sufficient capacity and finds the population optimum. With `t` given, we can translate a predicted noise into a clean estimate by rearranging the observation equation. That translation also changes the scale of prediction errors.

## Convert the same noise error at three times

Suppose the true noise is `ε` and the predicted value is `ε + δ`. Subtract the predicted noise contribution from the observation and divide by the clean coefficient. The result is `x̂ = x − √(t / (1 − t)) δ`. A fixed noise error gets amplified when the clean contribution is small.

| Noise fraction t | Multiplier on absolute error | Clean error if δ = 0.1 |
| --- | --- | --- |
| 0.2 | 0.5 | 0.05 |
| 0.5 | 1 | 0.10 |
| 0.9 | 3 | 0.30 |

An average over all noise levels conceals this variation. The conversion also becomes undefined at exactly one. At that endpoint the noisy value carries no information about the particular clean draw independent of the noise. The model can only rely on the prior for the clean data.

### Quick check

At `t = 0.8` the absolute noise prediction error is 0.15. What is the absolute error after converting to a clean prediction?

> Take the square root of `0.8 / 0.2`, then multiply by the given noise error.

**0.3**. The conversion doubles the error magnitude and multiplies squared error by four.

## Locate time in the training batch

The function `draw` first samples two independent signs, then adds a little Gaussian variation. The resulting data occupy four small clouds. Time has shape `[n, 1]`, so each point uses one corruption level for both coordinates. The noise tensor has shape `[n, 2]`, giving separate disturbances. Concatenating time produces the three channels expected by the first linear layer.

The network outputs two noise coordinates. Generating the held-out examples before training keeps a fixed set for comparing predictions. Each optimizer step draws a fresh training batch. The code averages squared errors across coordinates for each example before applying masks to report different ranges of time.

The recorded overall error is 0.330 versus 0.997 for always predicting zero. The high-noise subset has error 0.140, smaller than 0.281 in the low-noise subset. A more informative baseline can exploit the observation and time even without learning the four-cluster geometry.

## Construct a baseline with a known error curve

Use clean data and noise with independent, zero-mean, unit-variance coordinates. The observation then has variance one. Its covariance with the noise is `√t`. The best linear estimate through the origin is `√t y`, and its population mean squared error is `1 − t`.

```python
import torch

gen = torch.Generator().manual_seed(7)
x = 2 * torch.randint(2, (40000, 1), generator=gen).float() - 1
eps = torch.randn(40000, 1, generator=gen)
t = torch.tensor([0.1, 0.5, 0.9])
y = (1 - t).sqrt() * x + t.sqrt() * eps
pred = t.sqrt() * y
mse = (pred - eps).square().mean(0)
print(mse)
torch.testing.assert_close(mse, 1 - t, atol=0.025, rtol=0)
```

The expected errors are 0.9, 0.5 and 0.1. This experiment removes the small clean jitter to make the variance assumption exact. A nonlinear estimator can also use the discrete sign structure. Compare both methods on identical inputs before attributing an improvement to learned structure.

## Decide which checkpoint wins

At `t = 0.2` and `t = 0.8` model A has noise mean squared errors 0.04 and 0.16. Model B gives 0.16 and 0.09. Weight the two times equally. Which model wins for noise prediction and which for clean reconstruction?

> Multiply each noise mean squared error by `t / (1 − t)` before averaging the clean errors.

### Worked solution

The noise averages are 0.10 for A and 0.125 for B, so A wins. The clean averages are `(0.25 × 0.04 + 4 × 0.16) / 2 = 0.325` and `(0.25 × 0.16 + 4 × 0.09) / 2 = 0.20`, so B wins. For a generator, also evaluate the full reverse trajectory because errors at later calls depend on earlier predictions.
