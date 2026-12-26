# How do you score two forecasts that made the same call?

Two weather stations both predict rain tomorrow. One reports a 55 percent chance and the other 99 percent. A commuter deciding whether to carry a jacket might make the same choice from either message. A planner scheduling an outdoor event may care deeply about the difference. To evaluate the information in the probabilities, retain them all the way to the scoring function.

For a binary outcome `y` equal to zero or one and a forecast `p` for outcome one, the binary Brier score used here is the average of `(p − y)²`. Lower is better. A perfect forecast incurs zero. A confident prediction of the wrong outcome can cost nearly one. Some multiclass conventions sum over both binary class coordinates and give twice this value, so specify the definition when comparing reports.

A scoring rule is strictly proper when a forecaster minimizes expected loss by reporting the actual event probability. This property gives a clear target even when outcomes are random. Predicting a certain outcome on every case can boost the appearance of confidence without improving the underlying information.

## Separate unavoidable variation from forecasting error

Suppose rain occurs with probability `q = 0.6`. The expected score for a constant forecast is `q(1 − p)² + (1 − q)p²`. Expand the square and complete it again around q. The result is `q(1 − q) + (p − q)²`. The first term is the uncertainty of the outcome. The second is the cost of departing from its probability.

| Forecast p | Decision above 0.5 | Irreducible term | Extra error | Expected score |
| --- | --- | --- | --- | --- |
| 0.6 | Rain | 0.24 | 0 | 0.24 |
| 0.7 | Rain | 0.24 | 0.01 | 0.25 |
| 0.9 | Rain | 0.24 | 0.09 | 0.33 |

All three decisions agree. The expected accuracy in each case is 60 percent. The probability score rewards the first forecast because it represents the underlying frequency faithfully. A perfectly calibrated forecast need not achieve zero loss on an uncertain outcome.

### Quick check

Under the same rain probability of 0.6, what is the expected Brier score of a forecast of 0.4?

> The gap between the forecast and event probability is −0.2. Square the gap and add the uncertainty term.

**0.28**. The extra cost is 0.04. A forecast of 0.8 would incur the same expected squared error even though the thresholded decisions differ.

## Explain the last two columns of the lab output

The ten recorded outcomes contain seven rainy days. Every candidate probability exceeds one half, so the forecast is always rain and the accuracy remains 0.7. The identity in the assertion uses the empirical rate. For the constant 0.7 the squared gap vanishes and the Brier score is 0.21.

Log loss uses the negative logarithm of the probability assigned to the realized outcome. At 0.99, each of the three dry days costs about `−log(0.01) = 4.605` nats. The mean log loss rises to about 1.389 while the Brier score stays below 0.3. The two scores respond differently to highly confident mistakes. Decide which behavior fits your application before inspecting the ranking.

## Compare two calibrated forecasts with different detail

A forecaster can be calibrated on the whole sample yet miss useful differences between groups. Create two equally sized groups with observed event rates one quarter and three quarters. Compare a single global forecast with group-specific forecasts.

```python
import numpy as np

y = np.array([[0., 0., 0., 1.], [0., 1., 1., 1.]])
global_p = np.full_like(y, .5)
group_p = np.array([[.25], [.75]])
first = np.mean((global_p - y)**2)
second = np.mean((group_p - y)**2)
print(first, second)
np.testing.assert_allclose([first, second], [.25, .1875])
assert global_p.mean() == group_p.mean() == y.mean()
```

Both forecast averages match the overall event rate. The second model separates higher-risk and lower-risk groups and reduces average squared error. Here the probabilities were chosen to explain this exact table. To claim predictive improvement, estimate group rates on earlier observations and score them on fresh ones.

## Compute and interpret a skill score

A reference forecast gets Brier score 0.20. A new forecast gets 0.16 on exactly the same held-out cases. Define skill as `1 − score_model / score_reference`. Calculate it and explain what happens if the reference score is zero.

> Compare the reduction in loss with the original loss. Consider whether a perfect baseline leaves any room for relative improvement.

### Worked solution

The reduction is 0.04, one fifth of the reference error. Skill is 0.20, or a 20 percent relative reduction in squared probability error. This is different from a twenty-point change in classification accuracy. With a zero reference score the ratio is undefined. Report absolute scores and the number of evaluated cases. Keep the reference forecast and data period fixed when comparing skill across models.
