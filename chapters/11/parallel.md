# How do two replicas take the same step?

Imagine two processes holding copies of a linear model. Each sees a different half of the data. If they independently update their weights, they generally end up with two different models. DistributedDataParallel, DDP, keeps the replicas aligned by coordinating gradients during backward computation. The optimizer on each rank can then apply the same update locally.

A process group identifies the ranks that participate in communication. An all-reduce combines local tensors with an operation such as summation and returns the same combined result to every participant. Under its ordinary configuration, DDP effectively averages parameter gradients across the group. The local loss reduction determines what that average means.

Three assumptions make a single-process comparison straightforward. Start from the same parameters, evaluate equal-sized local batches with a mean loss and use identical optimizer settings and state. If a layer depends on other examples in its local batch, also check whether its computation agrees with a single global forward pass.

## Derive a synchronized update from individual slopes

Consider `prediction = wx` with target `y = x`, zero initial weight and squared loss. The derivative for one example is `2(wx − y)x`. At zero this becomes `−2x²`. Give each process two inputs and compute the mean derivative locally.

| Rank | Inputs | Per-example derivatives | Local mean |
| --- | --- | --- | --- |
| 0 | 1, 2 | −2, −8 | −5 |
| 1 | 3, 4 | −18, −32 | −25 |

Averaging the two means gives −15. The four derivatives sum to −60, so their full-batch average agrees. With learning rate 0.02 each rank subtracts `0.02 × (−15)` from zero, reaching 0.3. Without synchronization, the two weights would have reached 0.1 and 0.5. Their average happens to equal 0.3 for this plain SGD step. Averaging independent parameter updates after many local steps is a different algorithm.

### Quick check

Keep the same local mean derivatives and initial weight. What new weight results from the synchronized step at learning rate 0.04?

> Compute the average derivative first. The optimizer subtracts the rate times that signed value.

**0.6**. Both ranks receive the same −15 and apply the same update. Doubling the learning rate doubles this first step.

## Map the arithmetic onto the two real processes

The baseline uses Gloo and a temporary file rendezvous to let two local processes find each other. Each process builds the same bias-free layer, zeros its weight and wraps it in DDP. The explicit call to `chunk(2)[rank]` assigns inputs. Wrapping a model does not divide a dataset automatically.

In this program the target is `2x`, giving derivatives `−4x²` at zero. The local means are −10 and −50. During backward the replicas obtain an average of −30. The smaller rate of 0.01 therefore yields the same final weight 0.3 as in our earlier example. The assertion runs on both ranks. The `finally` block tears down the process group on exit.

All ranks must reach compatible collectives in compatible order. A print guarded by rank zero is harmless. A backward pass guarded by rank zero would leave its peer outside the expected gradient synchronization.

## Simulate unequal gradient contributions

Change the partition to one example on the first rank and three on the second. Compare a plain rank average with the actual full-batch derivative. Then scale the local means to compensate for the final division by world size.

```python
import torch

x = torch.arange(1., 5.)
parts = x.split([1, 3])
per_rank = torch.stack([(-2 * chunk.square()).mean() for chunk in parts])
counts = torch.tensor([len(chunk) for chunk in parts])
plain = per_rank.mean()
scaled = (per_rank * len(parts) * counts / counts.sum()).mean()
reference = (-2 * x.square()).mean()
print(plain.item(), scaled.item(), reference.item())
torch.testing.assert_close(scaled, reference)
assert not torch.isclose(plain, reference)
```

The ordinary rank mean is about −10.67. The first rank’s single example receives half the total influence. Scaling each local mean by `world_size × local_count / global_count` restores the sample mean of −15. A real implementation must agree on the global count before the backward pass, especially when the valid tokens vary by rank.

## Diagnose a factor-of-two mismatch

Two ranks each process four examples. A reference process uses the mean squared loss over all eight. Each distributed rank mistakenly uses the sum of its own four losses. Assuming identical per-example computations and ordinary DDP averaging, by what factor does the synchronized derivative differ from the reference? Give a direct repair.

> Write the sum of all eight gradients as a single variable. Identify the denominator in each computation.

### Worked solution

Let the full sum be `G`. The reference uses `G / 8`. DDP averages the two local sums, yielding `G / 2`, which is four times as large. Use a local mean over each group of four or divide each sum by four before backward. The factor depends on the local count. Verify by comparing parameter gradients before either optimizer steps. An optimizer with adaptive scaling can make a loss-normalization mistake hard to spot in the resulting weights alone.
