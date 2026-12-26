# How much can you change with a thin update to a large matrix?

A pretrained layer already maps its inputs to useful features. You want a separate version for each of several tasks. Saving an entire replacement matrix for every task is costly. Low-rank adaptation, or LoRA, freezes the shared matrix and learns a change that factors through a narrow intermediate dimension.

Write the original weight as `W` with shape `[out, in]`. A rank-limited update is `B A`, with `A` of shape `[r, in]` and `B` of shape `[out, r]`. The first matrix extracts `r` numbers from the input. The second expands them into an output correction. Every correction lies in the span of the columns of `B`.

For simplicity the lab uses unit scaling and no dropout. For a row batch `X`, the adapted layer is `X Wᵀ + (X Aᵀ) Bᵀ`. Once training finishes, the distributive law allows us to combine the change with the frozen weight for a single task. Keeping adapters separate remains useful when switching between several tasks.

## Build a rank-one change you can see

Choose `A = [1, −1, 0]` and a column `B = [2, 3]ᵀ`. The update reads the difference between the first two input features. It sends that single number to two outputs in a fixed ratio.

| Input row | Intermediate value | Output correction |
| --- | --- | --- |
| [4, 1, 7] | 3 | [6, 9] |
| [2, 2, 9] | 0 | [0, 0] |
| [0, 1, 5] | −1 | [−2, −3] |

The correction matrix has rows `[2, −2, 0]` and `[3, −3, 0]`. Every change points along the same line, possibly in reverse. A task that needs independent changes along both output axes may need a larger rank. The base layer itself can still have full rank.

### Quick check

A frozen projection has 256 input features and 128 outputs. How many parameters do two rank-four factors train, excluding biases and any scaling constant?

> Count four rows of the input width and four columns of the output height.

**1536**. The factors contain `4 × 256 + 128 × 4` numbers. A dense change would contain 32,768.

## Separate expressiveness from the merge test

The lab constructs a synthetic target by adding a product of two rank-two factors to the base. This deliberately puts a perfect solution within the capacity of the adapter. Only `a` and `b` are passed to Adam. The first starts random and the second starts at zero, so the initial model matches the base while the second factor can immediately receive a gradient.

The input batch uses 128 examples and a separate 32 examples test the result. The reported 56 trainable numbers compare with 192 for a dense change. The target error rounds to zero at seven decimal places. This outcome relies on the construction of the task.

The other comparison uses `merged = base + b @ a`. Its maximum discrepancy of roughly `2.9e−6` reflects different floating-point evaluation orders. Merge equivalence should hold even for a poorly trained adapter because it is an algebraic identity.

## Measure an error that more training cannot remove

Take a desired diagonal correction with independent gains five, two and one. Use a singular value decomposition to construct the best approximation at each rank under squared Frobenius error, the sum of squared matrix entries.

```python
import torch

change = torch.diag(torch.tensor([5., 2., 1.]))
u, s, vt = torch.linalg.svd(change)
errors = []
for rank in (1, 2, 3):
    b = u[:, :rank] * s[:rank]
    a = vt[:rank]
    errors.append((change - b @ a).square().sum())
print(torch.stack(errors))
torch.testing.assert_close(torch.stack(errors), torch.tensor([5., 1., 0.]))
```

Dropping the two smallest singular directions costs `2² + 1² = 5`. Restoring the second leaves one unit. This bound concerns matrix error. If actual inputs rarely activate the omitted directions, the error in layer outputs can be smaller than the raw matrix difference suggests.

## Budget several adapters for the same base

A square projection has width 1024. Each stored coefficient uses two bytes. Compare storage for ten independent dense task weights with a shared base and ten rank-eight adapters. Does deploying a single merged model reduce the projection size?

> Include the shared base once. Count both factors for every task and divide bytes by 1,048,576 to obtain MiB.

### Worked solution

One dense projection uses 2 MiB. Ten copies take 20 MiB. Each adapter adds `8 × (1024 + 1024) × 2 = 32,768` bytes. The shared collection uses 2.3125 MiB including the base. A single merged projection still takes 2 MiB at this precision. The storage savings come from sharing the base across tasks. Optimizer state, activations and runtime memory require a separate accounting.
