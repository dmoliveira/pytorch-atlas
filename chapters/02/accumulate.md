# What exactly is one training example worth?

A graphics card holds only two large images at once. You want each update to represent five images. One solution is to process them in groups of two, two and one. The last group presents a subtle problem. If each group contributes the same amount, its only image has twice the influence of any image in the other groups.

Decide what you are averaging before choosing an implementation. For a mean over examples, each of the five losses should carry weight one fifth. Differentiation is linear, so the gradient of a weighted sum equals the same weighted sum of gradients, provided all terms are evaluated at the same parameter values. That last condition explains why we wait until all groups have contributed before stepping the optimizer.

PyTorch adds derivatives into each leaf’s gradient buffer. A backward call can release its own intermediate activations while the buffer survives. Running several smaller forward and backward passes therefore lets you keep the parameter gradients and carry only one group’s intermediate activations at a time. This technique is called gradient accumulation.

## Give the last group the right vote

Suppose each image gives the following derivative with respect to one scalar weight. A negative contribution would push that weight up under gradient descent. The last image points strongly in the other direction.

| Group | Individual derivatives | Sum | Local mean | Share of global mean |
| --- | --- | --- | --- | --- |
| A | −4, −2 | −6 | −3 | −1.2 |
| B | −2, −2 | −4 | −2 | −0.8 |
| C | 8 | 8 | 8 | 1.6 |

The global derivative is `(−6 − 4 + 8) / 5 = −0.4`. Averaging the three local means gives `(−3 − 2 + 8) / 3 = 1`. The discrepancy changes the direction of the update. Both implementations may report smooth loss values, so inspect a gradient directly before trusting a long training job.

Two equivalent recipes are available. Sum each group’s losses and divide by five, or multiply each group mean by its fraction of the sample count. The first keeps the denominator explicit and works naturally when the groups have different lengths.

### Quick check

If the final image’s derivative were 5 instead of 8, what would the correct mean derivative be over the five images?

> Replace only the final sum. The earlier two groups still contribute −10 together.

**-1**. The total becomes −5 and the sample count remains five. Equal weighting of the three local means would incorrectly give zero.

## Explain why the lab saves a clone

For the squared residual `(wx − 1)²`, the derivative at `w = 0` is `−2x`. The four inputs give −2, −4, −6 and −8. A full mean gives −5. The first backward pass saves this reference using `clone()` so that later changes to a gradient buffer cannot change the reference.

The line `w.grad = None` starts a fresh accumulation. The first chunk adds −0.5 and the second adds −4.5 because each uses the common denominator four. Each backward call sees a fresh graph built from its own inputs. There is no need to keep an old graph alive. A zeroing call inside this loop would discard earlier work, while an optimizer step inside it would change the evaluation point.

## Count valid tokens in padded sentences

For token-level training, two sequences of different lengths should get different weights if the objective averages over valid tokens. Predict the result if you accidentally average the two sentences equally.

```python
import torch

groups = [torch.tensor([1., 2., 3.]), torch.tensor([10.])]
w = torch.tensor(0., requires_grad=True)
tokens = sum(g.numel() for g in groups)
for g in groups:
    ((w - g).square().sum() / tokens).backward()
reference = -2 * torch.cat(groups).mean()
equal_sentences = -2 * torch.stack([g.mean() for g in groups]).mean()
print(w.grad.item(), equal_sentences.item())
torch.testing.assert_close(w.grad, reference)
assert w.grad.item() == -8 and equal_sentences.item() == -12
```

The short sentence contains the largest target. Equal sentence weighting gives that target half of the total weight. Token weighting gives it a quarter. If your objective really values every sentence equally, the first choice may be appropriate. Write the objective in the experiment record and use its denominator for validation too.

## Investigate a failed equivalence test

A team switches from one large forward pass to four equal chunks. All losses are scaled correctly and the optimizer steps once, yet the gradients differ substantially. The network uses training-mode batch normalization. Explain the discrepancy and design a control experiment.

> Ask whether a particular example’s output can depend on the other examples in the same forward pass.

### Worked solution

Batch normalization uses statistics computed from the current input group in training mode. Splitting the batch changes those statistics and therefore the individual losses themselves. Its running statistics can also update four times. Compare two copies with identical weights, fixed normalization statistics and stochastic layers disabled. Leave gradients enabled and compare the buffers before either optimizer steps. Small rounding differences are plausible. A large discrepancy in this control directs attention back to the reductions, sample order and gradient clearing.
