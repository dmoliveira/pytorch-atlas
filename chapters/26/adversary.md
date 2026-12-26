# What does it mean for two learners to reach a truce?

Suppose real measurements follow a normal distribution centered at two with standard deviation one. A generator can add a single learned shift to standard normal noise. It can represent the correct distribution exactly. A discriminator receives one number at a time and tries to tell generated examples from real ones.

Training alternates two problems. The discriminator learns a classification boundary while the current generated examples stay fixed. The generator then moves its output in a direction that makes the updated discriminator give it a higher score. Each step changes the problem the other learner will face next. A falling loss for one participant can make the other participant’s loss rise.

This tiny setting gives us a reference unavailable in many large generative models. The correct shift is two. We can track it directly while examining both losses. When the distributions coincide and the classes have equal weight, a discriminator with no extra information should assign one half everywhere.

## Derive an ideal judge before training anything

Write the current shift as `m`. For equally likely classes, the optimal discriminator logit is the log of the real density divided by the generated density. The common Gaussian constants cancel, leaving `((x − m)² − (x − 2)²) / 2`. Expanding cancels the quadratic terms, which explains why a linear judge is sufficient for this particular game.

| Generator shift m | Ideal logit | Boundary where score is zero |
| --- | --- | --- |
| 0 | 2x − 2 | 1 |
| 1 | x − 1.5 | 1.5 |
| 2 | 0 | Every point |

At shift two both input distributions match. The lab adds one real loss and one fake loss before averaging the batch. A constant prediction of one half therefore gives discriminator loss `2 log 2 ≈ 1.386`. The generator uses one term, yielding `log 2 ≈ 0.693`.

### Quick check

If the shift is zero, what is the ideal discriminator logit for an observation of three?

> Substitute the observation into the first row of the table. Report the score before the sigmoid.

**4**. The value `2 × 3 − 2` is positive, so the observation favors the real distribution.

## Keep each optimizer on the intended side

The generator’s only parameter is `shift`. The linear judge has a weight and a bias, and each optimizer owns a separate parameter list. The expression `judge(fake.detach())` in the discriminator step treats the generated observations as constants. Updating the judge cannot send gradients into the shift through that route.

In the second step `judge.requires_grad_(False)` freezes the discriminator parameters. The forward call still computes a differentiable function of `fake`. Calling the updated judge again builds the correct graph for the generator step. Wrapping the entire call in `torch.no_grad()` would also remove the path the generator needs.

The recorded run ends near shift 2.033 with losses around 1.386 and 0.698. The printout combines measurements from adjacent updates. Small fluctuations remain because each batch contains new random draws. Repeating several seeds gives a better picture of stability.

## See why matching means can conceal missing variation

Let two empirical distributions share a mean of two but have different spreads. Construct a balanced classification problem and inspect the discriminator gradient at a neutral prediction. Then supply one extra feature.

```python
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

x = torch.tensor([0., 4., 1., 3.])
y = torch.tensor([1., 1., 0., 0.])
features = torch.stack([torch.ones_like(x), x, (x - 2).square()], 1)
w = torch.zeros(3, requires_grad=True)
loss = binary_cross_entropy_with_logits(features @ w, y)
grad, = torch.autograd.grad(loss, w)
print(grad)
torch.testing.assert_close(grad, torch.tensor([0., 0., -0.75]))
```

The intercept and raw-value gradients cancel. The squared deviation has value four on the real samples and one on the generated ones, so its gradient favors a positive coefficient. A richer judge can expose the mismatch. The shift-only generator still lacks a degree of freedom for changing the spread.

## Design a test for a generator that learns scale

Extend the generator to `m + exp(a) ε` where the real data have mean two and standard deviation two. Which parameters reproduce the target? Propose a test that distinguishes a correct generator from one that merely fools the linear discriminator.

> Work out the two population moments. Reserve independent samples for evaluation.

### Worked solution

Set `m = 2` and `a = log 2`. Then the variance is `exp(2a) = 4`. Track the sample mean and standard deviation on fresh draws and compare the proportions outside a fixed interval around two. A discriminator using the squared deviation can detect variance differences the original judge misses. Repeat the comparison across seeds and report uncertainty, since exact equality of sample moments is unlikely even for a correct simulator.
