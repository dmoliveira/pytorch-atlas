# What can change inside a frozen model?

A lab has a visual encoder trained on many images but only a small set of labeled parts from a new camera. One economical experiment keeps the encoder fixed and learns a new classifier on its output vectors. This is a linear probe when the classifier consists of one affine layer. It asks how accessible the new labels already are in the existing representation.

Think of the model as two functions. The body maps an image to features. The head maps those features to logits. A frozen body makes this a smaller optimization problem and can let you cache feature vectors. Caching is valid only if you intend to reuse exactly those representations. Random crops, stochastic layers or later encoder updates would make a stale feature table describe a different experiment.

Freezing requires attention to three mechanisms. Parameter flags control whether autograd computes parameter gradients. Optimizer parameter groups determine which values a step can update. Module mode controls behaviors such as dropout and running statistics. A reliable freeze checks the state and outputs you actually intend to preserve.

## Budget a new head and a feature cache

An encoder produces a 128-value vector per image. You have 1,000 images and want to predict six part types. Give every logit its own weight row and bias. Estimate space for single-precision values before adding optimizer buffers or file metadata.

| Quantity | Value count | Bytes |
| --- | --- | --- |
| Weight matrix | 6 × 128 = 768 | 3072 |
| Bias vector | 6 | 24 |
| Cached features | 1000 × 128 | 512000 |

The head contains 774 learned scalars. Each cached image costs 512 bytes. Once you have a deterministic cache, trying several heads can avoid recomputing the body each epoch. Keep row identifiers, split assignments and the encoder version with the vectors. Otherwise an apparently valid cache can pair old features with new labels.

### Quick check

Replace the six-way head with a single binary logit while keeping all 128 features. How many learned scalars will the new head contain?

> One output needs one weight per feature and one offset.

**129**. A binary loss that accepts a single logit can represent a two-class decision with one row of weights and one bias.

## Identify what each line actually freezes

The lab uses a small randomly initialized network to isolate the mechanics. It demonstrates state preservation. Evidence that pretraining improves a particular vision task would require a separately trained encoder and a controlled comparison.

`requires_grad_(False)` disables gradient requests on the body’s parameters. `eval()` puts its batch normalization layer in evaluation mode. The dictionary comprehension clones the complete state, including running statistics and a batch counter. The new head receives eight features and produces two outputs, giving `2 × 8 + 2 = 18` adjustable scalars. The optimizer sees only this head.

After one training step the final loop compares every stored value in the body. This test can catch a moving buffer that an inspection of `named_parameters()` alone would overlook. If a surrounding model calls `train()` recursively each epoch, reapply the intended evaluation mode to the frozen submodule.

## Move a buffer without taking a gradient

Use a single normalization feature and two batches whose values are easy to inspect. Predict the running mean after one training pass with momentum 0.5 starting from zero.

```python
import torch

norm = torch.nn.BatchNorm1d(1, momentum=.5)
norm.requires_grad_(False)
batch = torch.tensor([[2.], [6.]])
with torch.no_grad():
    norm.train()
    norm(batch)
    first = norm.running_mean.clone()
    norm.eval()
    norm(batch + 10)
print(first.item(), norm.running_mean.item(), norm.num_batches_tracked.item())
assert first.item() == norm.running_mean.item() == 2
assert norm.num_batches_tracked.item() == 1
```

The first batch mean is four. The running estimate combines half the old value and half the new mean, yielding two. The second batch has a much larger mean, but evaluation leaves the stored estimate unchanged. The counter records one training batch. No optimizer appears anywhere in the experiment.

## Test whether transfer is worth its cost

You can run three training configurations on a small labeled dataset. Propose a comparison that separates the value of pretrained features from the effect of adjusting them. Explain how you would keep repeated views of the same physical part from inflating the result.

> Include a control with the same architecture and no pretraining. Keep a shared test population outside all tuning decisions.

### Worked solution

Compare a frozen random encoder with a fitted head, a frozen pretrained encoder with the same head design and a pretrained encoder whose last block can also change. Split by physical part before generating crops or additional views. Use the same metric, training examples and a declared tuning budget for each configuration. Compare the first pair to estimate the value of the representation under a fixed probe. The second pair tests the extra benefit of adaptation. Report time and memory as well as test performance because the third run needs backward computation through additional layers.
