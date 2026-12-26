# What would you predict with no features?

A courier service wants arrival-time estimates. Before building a model, imagine a broken scanner that loses every input feature but retains a history of completed trips. The system must still display one number for every new trip. What constant should it use? The answer depends on how the service measures errors.

For mean absolute error, MAE, a mistake of ten minutes counts twice as much as a mistake of five minutes. For mean squared error, MSE, it counts four times as much. A constant that performs well under one rule can be unnecessarily sensitive or insensitive to long delays under the other. Choose the unit of evaluation before comparing algorithms.

A useful baseline solves a smaller version of the same decision problem using information that would genuinely be available. Fit it on the same training labels, score it on exactly the same evaluation rows and report it next to the proposed predictor. Then the improvement estimates how much the extra information and model contribute together.

## Find the best constant for an uneven route

Five completed trips took 8, 9, 10, 11 and 32 minutes. Their median is 10 and their mean is 14. Compare the absolute errors for those two proposals.

| Trip duration | Error at 10 | Error at 14 |
| --- | --- | --- |
| 8 | 2 | 6 |
| 9 | 1 | 5 |
| 10 | 0 | 4 |
| 11 | 1 | 3 |
| 32 | 22 | 18 |

The absolute totals are 26 and 36, giving MAEs of 5.2 and 7.2 minutes. Imagine sliding the prediction a little to the right from 10. The three trips at or below 10 each get a larger error, while the other two improve. Moving left from 10 also increases the total. This counting argument explains why any median minimizes the absolute-error objective.

For squared error, the two totals are 490 and 410. The large residual on the final trip matters more. Differentiating the sum of squared residuals gives twice the sum of signed prediction errors. The derivative vanishes at their arithmetic mean, making 14 the preferred constant for MSE.

### Quick check

A sixth completed trip took 12 minutes. Choose the midpoint of the two middle durations as the new median. What value do you get?

> Insert 12 into the ordered list before choosing the middle pair.

**10.5** minutes. The middle durations are now 10 and 11. Every point between them attains the same total absolute error.

## Quantify the value of the lab feature

The generator simulates 200 trips. Its one feature varies between 1 and 20 and the expected duration changes by two units for each additional feature unit. The random term spreads observations around that relationship. The fixed split assigns 150 rows to fitting and 50 to validation. Both estimators receive identical arrays.

The median predictor returns one training-derived number. The linear model learns a slope and intercept. The recorded validation MAEs are about 9.03 and 0.84, a reduction of about 8.19 time units on these rows. The data-generating rule is particularly favorable to a linear model. Test routes with bends, changing traffic patterns or new regions before expecting a similar reduction elsewhere.

## Compare against a stronger constant

A line can beat a global constant simply by identifying two kinds of trip. Add a route-specific median and see how much improvement remains on a small held-out set.

```python
import numpy as np

train = np.array([[8., 9., 10.], [28., 29., 30.]])
observed = np.array([10., 28., 9., 30.])
route = np.array([0, 1, 0, 1])
global_error = abs(observed - np.median(train))
route_error = abs(observed - np.median(train, axis=1)[route])
print(global_error.mean(), route_error.mean())
np.testing.assert_allclose([global_error.mean(), route_error.mean()], [9.75, .75])
```

The global median is 19. The two route medians are 9 and 29. Knowing only the route cuts the held-out MAE by nine minutes. A proposed network should now compete with that cheap lookup when route identity is available. For an unseen route, define a fallback before you score any test rows.

## Decide whether one average settles a comparison

Two methods have absolute errors of `[1, 1, 1, 17]` and `[4, 4, 4, 4]` minutes on the same four trips. Which wins by MAE? Which wins most individual trips? Recommend an additional diagnostic for a service sensitive to very late arrivals.

> Subtract the errors trip by trip. A win count discards the size of each difference.

### Worked solution

The first MAE is 5 and the second is 4. The first method wins three trips by three minutes each, then loses one by thirteen. Its nine minutes of savings fail to cover the final loss. Inspect signed arrival errors to distinguish early from late predictions and report the fraction exceeding a predefined lateness tolerance on a much larger evaluation period. Four trips cannot establish a reliable tail rate.
