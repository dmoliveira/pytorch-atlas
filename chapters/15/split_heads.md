# How can two heads read the same sequence differently?

A transformer position might benefit from a nearby delimiter and a distant subject at the same time. A single attention distribution mixes the values using one set of weights. Multiple heads let different projected coordinates use different distributions. An output projection then recombines the resulting features.

Start with a tensor of shape `[B, T, C]` for batch, time and model width. A single linear projection produces `3C` coordinates per token. Split those coordinates into queries, keys and values. For `H` equally sized heads, each block needs `D = C / H` coordinates per head. Divisibility is a design choice in this implementation.

Reshaping from `[B, T, C]` to `[B, T, H, D]` gives a name to the head coordinate. Transposing to `[B, H, T, D]` makes the last two axes suitable for a matrix product over tokens. The batch and head axes remain independent. A reshape alone cannot generally exchange time and head axes without moving values into the wrong groups.

## Recombine two heads at one position

Suppose two heads read three permitted tokens. Give each value one coordinate so each weighted sum is a single number. Use fixed probabilities to isolate the mixing calculation.

| Head | Weights over tokens | Values | Head output |
| --- | --- | --- | --- |
| 0 | 0.5, 0.25, 0.25 | 2, 4, 8 | 4 |
| 1 | 0.1, 0.2, 0.7 | 10, 0, 5 | 4.5 |

The first head computes `1 + 1 + 2 = 4`. The second computes `1 + 0 + 3.5 = 4.5`. Concatenation produces `[4, 4.5]`. An output projection with rows `[1, 1]` and `[1, −1]` returns `[8.5, −0.5]`. A head output lies within the range of its own scalar values here. The subsequent projection can move beyond those bounds.

### Quick check

Keep both distributions fixed and increase the final value of head 1 from 5 to 7. By how much does the first projected coordinate increase?

> The changed value has weight 0.7 in its head. The first projection row adds that head with coefficient one.

**1.4**. The head output rises by `0.7 × 2`, and the first projected coordinate rises by the same amount.

## Trace the shape transformations in the lab

The projection maps width twelve to thirty-six. After splitting and transposing, each query, key and value block has shape `[2, 3, 5, 4]`. The score matrix is `[2, 3, 5, 5]` and the divisor is the square root of four. A single five-by-five causal mask broadcasts across all six batch-head combinations.

The program checks the per-head weighted sums against `scaled_dot_product_attention` before applying the output projection. It transposes the heads back beside the coordinates of each token and reshapes to the original width. Finally it changes the last input and compares all outputs. Earlier positions remain unchanged because no earlier query can read that last key or value. The final position does change, which also shows the test perturbation reached the network.

## Write an incorrect reshape that passes a shape test

Label every coordinate with a distinct integer. Compare a proper time-head exchange with a direct reshape that produces the same dimensions. Inspect which tokens the first head actually receives.

```python
import torch

x = torch.arange(12).reshape(1, 3, 4)
correct = x.reshape(1, 3, 2, 2).transpose(1, 2)
wrong = x.reshape(1, 2, 3, 2)
print(correct[0, 0].tolist(), wrong[0, 0].tolist())
assert correct.shape == wrong.shape
assert correct[0, 0].tolist() == [[0, 1], [4, 5], [8, 9]]
assert not torch.equal(correct, wrong)
torch.testing.assert_close(correct.transpose(1, 2).reshape_as(x), x)
```

The wrong version gives the first head `[0, 1]`, `[2, 3]` and `[4, 5]`. The first two pairs belong to the same token. Such a bug can mix future information into an earlier position before the causal mask is applied. A numbered tensor is often more informative than a random tensor for checking index semantics.

## Estimate the memory cost of adding heads

A direct implementation materializes scores for batch size two, sequence length 512, model width 256 and eight heads in float32. How many MiB does the score tensor alone require? What changes if you double the head count while holding model width fixed?

> The score tensor has one square matrix per batch element and head. Each float32 value uses four bytes.

### Worked solution

The tensor holds `2 × 8 × 512² = 4194304` values, requiring 16 MiB. Sixteen heads double that allocation to 32 MiB while head width falls from 32 to 16. The total query, key and value widths stay fixed. The arithmetic per dot product shrinks while the number of score matrices grows. Fused attention kernels can avoid storing the complete score tensor, so the calculation describes the explicit implementation and provides a reference for profiling.
