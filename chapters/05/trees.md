# What happens at the edge of a decision rule?

A warehouse adds a fixed handling delay whenever an item crosses a size limit. Travel time also rises smoothly with distance. A useful predictor has to represent a sudden jump and a smooth trend at the same time. Before fitting a model, draw both components separately. This picture tells you where two model families might make quite different errors.

A regression tree asks threshold questions about coordinates and assigns a constant value to each final region, called a leaf. A single split can represent an abrupt step if the data locate its boundary. Approximating a curved surface with flat regions takes additional splits. Boosting adds trees sequentially, each seeking improvements to the current prediction under a chosen objective.

A network built from affine layers and ReLUs produces a continuous piecewise affine function. It can create a steep ramp between nearby observations. It cannot make an actual jump with finite weights. With a finite sample, however, a sufficiently narrow ramp can agree with a discontinuous rule at every observed point. Test the small region where the explanations differ.

## Compare a split and a narrow ramp

Let a rule add four minutes only for positive size margins `s`. A proposed continuous approximation is `20 × (ReLU(s + 0.1) − ReLU(s − 0.1))`. Below −0.1 both terms are zero. Above 0.1 their difference is 0.2. Between them only the first contributes.

| Margin | Exact step | Ramp | Absolute miss |
| --- | --- | --- | --- |
| −0.2 | 0 | 0 | 0 |
| −0.05 | 0 | 1 | 1 |
| 0 | 0 | 2 | 2 |
| 0.05 | 4 | 3 | 1 |
| 0.2 | 4 | 4 | 0 |

The overall MAE on these five rows is 0.8. If the test data contained only the endpoints, the models would appear identical. The exact convention at equality also matters when a device rounds measurements to discrete units. A rare boundary case on continuous synthetic data could be common in production.

### Quick check

At a margin of 0.075, how many minutes does the ramp add?

> Only the first ReLU contributes. Add 0.1 to the margin before multiplying by 20.

**3.5** minutes. The exact step adds four, so the ramp still has a half-minute error.

## Audit the fairness of the comparison

The target in the lab combines a jump of three at the first feature’s zero crossing with the square of the second feature. The remaining two features are independent distractions. A single call to `train_test_split` keeps the two methods paired. Fitting `StandardScaler` only on the training rows avoids letting the evaluation distribution set the input scale.

The XGBoost model uses `booster="gbtree"` and 60 trees of maximum depth three. The PyTorch network uses 24 hidden responses and 120 full-batch Adam updates. Both are scored by validation MAE. The recorded tree score near 0.14 and network score near 0.44 describe these particular settings. A tree count and a gradient-step count are different units of effort. Record wall time, hardware, tuning trials and the held-out split when comparing them.

## Move the same errors into different test sets

Build the ramp explicitly and score the boundary separately. Alter the fraction of near-boundary examples while keeping every model parameter fixed.

```python
import torch

s = torch.tensor([-1., -.05, .05, 1.])
step = 4 * (s > 0).float()
ramp = 20 * ((s + .1).relu() - (s - .1).relu())
near = s.abs() < .1
errors = (step - ramp).abs()
by_region = torch.stack([errors[near].mean(), errors[~near].mean()])
weights = torch.tensor([[.1, .9], [.9, .1]])
print(by_region.tolist(), (weights @ by_region).tolist())
torch.testing.assert_close(weights @ by_region, torch.tensor([.1, .9]))
```

Each boundary example misses by one. The outer examples are exact up to rounding. Weighting the boundary at 10 percent yields an MAE of 0.1. At 90 percent it becomes 0.9. When two datasets disagree about model quality, check the density near consequential thresholds as well as the overall feature ranges.

## Separate the two sources of error

Design a controlled experiment to learn whether the apparent tree advantage comes from the step, the square or their combination. Specify what remains fixed, how you will select hyperparameters and which results would support your explanation.

> Generate several targets for one fixed feature matrix. Pair the split and evaluation rows across methods for each target.

### Worked solution

Use three tasks on the same inputs, one with the step alone, one with the square alone and one with their sum. Keep row assignments fixed, tune each family on training and validation data under a common resource budget, then score a reserved test set. Report the difference in MAE within each task for several seeds, separating near-zero margins from the rest. A large advantage concentrated on the step task and the narrow band would support the boundary explanation. A similar gap on the smooth task would motivate checks of optimization, capacity and the search budget.
