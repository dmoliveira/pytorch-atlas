# Why does the same decay setting move two weights differently?

A model contains parameters with very different magnitudes. You want a regularizer that shrinks each by the same fraction at each update. Adding a squared-norm penalty to the objective gives a gradient proportional to each parameter. Under ordinary SGD that creates proportional shrinkage. Under an adaptive optimizer the processing applied to that gradient changes the result.

Adam keeps estimates of the first and second moments of gradients. It divides a bias-corrected first moment by the square root of a bias-corrected second moment plus a small epsilon. With coupled weight decay, the term `λw` is added to the data gradient before these estimates are updated. The regularizer therefore also influences the optimizer’s memory.

AdamW separates weight decay from that moment calculation. An update includes a direct parameter factor `1 − ηλ`, where `η` is learning rate and `λ` the decay coefficient, plus the Adam update formed from the data gradient. The distinction is easiest to isolate on a first step when the data gradient is explicitly zero.

## Solve the first update exactly enough to see the difference

Start fresh optimizers with learning rate 0.05 and decay coefficient 0.4. Use two positive weights, 2 and 8. In the coupled version the effective gradients are 0.8 and 3.2. After first-step bias correction the moments equal the gradient and its square. Ignoring epsilon for these nonzero values, their quotient is one.

| Initial weight | Coupled gradient | Adam decrease | AdamW decrease |
| --- | --- | --- | --- |
| 2 | 0.8 | 0.05 | 0.04 |
| 8 | 3.2 | 0.05 | 0.16 |

The coupled first step reduces both positive weights by about 0.05. That is a much larger fraction of 2 than of 8. AdamW multiplies by 0.98, removing two percent from each. Later Adam steps also depend on earlier gradients, so this first-step simplification cannot be applied uncritically throughout training.

### Quick check

With the same settings and an explicit zero data gradient, how much does AdamW subtract from a positive weight of 15 on the first step?

> Multiply the weight by the product of learning rate and decay coefficient.

**0.3**. The shrinkage fraction is 0.02. The new weight is 14.7.

## Read the absolute and relative columns together

The baseline uses initial weights 1 and 10, rate 0.1 and decay 0.2. Its Adam configuration uses the coupled default. The first row of reported absolute changes is approximately `[0.1, 0.1]`. Dividing by the initial weights gives relative changes 0.1 and 0.01.

AdamW instead gives absolute changes 0.02 and 0.2, with the same 0.02 relative change for each. `before = p.detach().clone()` preserves the original values even though the optimizer modifies the parameter in place. The explicit zero gradient tells the optimizer that this parameter participates in the step. A missing gradient can cause the optimizer to skip the parameter altogether.

## Measure decay over an entire schedule

Three steps with different learning rates compound their shrinkage multiplicatively. Compute an independent prediction for the final value and compare it with a fresh AdamW optimizer whose data gradients remain zero throughout.

```python
from math import prod
import torch

p = torch.nn.Parameter(torch.tensor(10., dtype=torch.float64))
rates = [.1, .05, .01]
decay = .2
opt = torch.optim.AdamW([p], lr=rates[0], weight_decay=decay)
for rate in rates:
    opt.param_groups[0]["lr"] = rate
    p.grad = torch.zeros_like(p)
    opt.step()
expected = 10 * prod(1 - rate * decay for rate in rates)
print(p.item(), expected)
assert abs(p.item() - expected) < 1e-10
```

The final parameter is about 9.683. The three factors are 0.98, 0.99 and 0.998. Even with a fixed decay coefficient, changing the learning-rate schedule changes cumulative shrinkage. If the optimizer already had nonzero moment estimates, an explicit zero gradient could still leave a nonzero adaptive contribution.

## Compare runs with different batch sizes

An epoch contains 100 optimizer updates in a small-batch run and 25 in a larger-batch run. Both use AdamW at a fixed learning rate and the same decay coefficient. Under a zero data gradient and zero initial moments, derive the per-step factor the larger-batch run needs to match the original epoch’s shrinkage.

> Write both epoch multipliers as powers. Solve for the factor raised to the twenty-fifth power.

### Worked solution

Let the original factor be `f = 1 − ηλ` with `0 < f < 1`. The original epoch multiplies by `f¹⁰⁰`. Matching it over 25 steps requires `g²⁵ = f¹⁰⁰`, so `g = f⁴`. At unchanged learning rate the matching coefficient is `(1 − f⁴) / η`. This matches only the isolated decay component. Gradient noise, moment estimates and the number of data-driven updates also change with batch size.
