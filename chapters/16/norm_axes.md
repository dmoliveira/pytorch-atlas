# Can another example change my prediction?

A service processes the same request alone and beside several unrelated requests. The returned vector changes. A common place to investigate is normalization. To predict the effect of changing one input value, identify every output that shares its mean and variance.

For a group of numbers, subtract the group mean and divide by the square root of its variance plus a small constant `ε`. The constant keeps the divisor positive even for a group of identical entries. Learned scale and shift parameters can then adapt the normalized coordinates. In this lesson we disable those learned adjustments to isolate which values share statistics.

For a matrix of examples by features, training-mode batch normalization computes separate statistics for each feature over examples. Layer normalization over the final feature dimension computes a separate set of statistics for each example. With higher-dimensional arrays, always inspect the exact dimensions being reduced. A different input layout changes the meaning of a normalization call.

## Normalize the same four values in two directions

Take two examples, `[1, 3]` and `[5, 3]`. Use the population variance for the forward normalization and ignore the tiny epsilon correction when the variance is positive. For an all-equal group, keep epsilon so its centered zeros remain zero.

| Group | Entries | Mean | Variance | Normalized values |
| --- | --- | --- | --- | --- |
| Feature 0 | 1, 5 | 3 | 4 | −1, 1 |
| Feature 1 | 3, 3 | 3 | 0 | 0, 0 |
| Example 0 | 1, 3 | 2 | 1 | −1, 1 |
| Example 1 | 5, 3 | 4 | 1 | 1, −1 |

Reassemble the first two rows by columns to get batch-normalized examples `[−1, 0]` and `[1, 0]`. The last two rows already describe the layer-normalized examples. The same input value 3 can become zero, positive one or negative one depending on its comparison group. A constant feature carries no contrast across this batch, yet it can be above or below its own example’s mean.

### Quick check

Add 10 to every coordinate of example 1 only. What is the new batch mean of feature 0?

> The first column contains the original 1 and the updated 15.

**8**. Example 0 stayed unchanged as input, but one of the statistics used to transform it moved from 3 to 8. With only two rows, the normalized signs can still look nearly unchanged.

## Check the reduction dimensions in the program

The lab uses three rows and three features to make changes in the other examples visible. The manual calculation uses `axis=0` for batch normalization and `axis=1` for layer normalization. Keeping the reduced axis as a singleton aligns the mean and variance with their correct groups during subtraction and division.

`correction=0` divides by the group size. This matches the variance used to normalize the current batch in the forward calculation. Running statistics kept for later evaluation have their own update rules. The script perturbs the last example by 100 and compares the first output row. Its largest change under training batch normalization is about 1.889. The layer normalization change is zero.

Calling `bn.eval()` switches this configured batch normalization layer to its stored statistics. Both test inputs now share a fixed reference, so changing a companion row leaves the first output unchanged. Always check whether tracking of running statistics was enabled in a model you receive.

## Test whether a future token leaks through normalization

A causal model carries an array with shape `[batch, time, channel]`. Compare normalization over channels at each position with normalization over the complete time-by-channel block. Perturb only the final token.

```python
import torch
from torch.nn.functional import layer_norm

x = torch.tensor([[[1., 2.], [3., 4.], [5., 6.]]])
altered = x.clone()
altered[:, -1] += 100
local = layer_norm(x, (2,))
wide = layer_norm(x, (3, 2))
print(local[0, 0].tolist(), wide[0, 0].tolist())
torch.testing.assert_close(local[:, 0], layer_norm(altered, (2,))[:, 0])
assert not torch.allclose(wide[:, 0], layer_norm(altered, (3, 2))[:, 0])
```

Both calls use layer normalization. Only the wider reduction lets the final token change the first one. A triangular attention mask cannot repair information already mixed by a previous operation. Apply a prefix-invariance test to the complete model, including preprocessing and normalization.

## Design a test for a frozen image encoder

A team freezes all encoder weights and trains a classifier on images grouped by camera. At evaluation, accuracy depends on which camera supplied the most recent training batch. Identify a stateful mechanism that could explain this, and propose a test that separates it from changes in the classifier.

> Inspect the state dictionary beyond named parameters. Keep the exact same probe image and classifier weights.

### Worked solution

Training-mode batch normalization can update running means and variances using the most recent camera’s distribution. Save two identical model copies, pass different camera batches through their frozen bodies in training mode without an optimizer step, then evaluate the same probe in evaluation mode. Compare stored buffers, body representations and head outputs. Repeat with both bodies kept in evaluation mode throughout. A difference only in the first experiment implicates changing normalization state.
