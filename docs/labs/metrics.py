"""Reduce metrics correctly

A validation rank with two correct predictions out of two should not count as much as a rank with 40 correct out of 100. Compute additive sufficient statistics on each rank, sum them globally and divide once.

For accuracy, reduce the correct count and total count. For F1, aggregate true positives, false positives and false negatives before taking the ratio. Ranking metrics may require gathering predictions. Make sure the sampler has not padded the dataset with duplicate rows.

One worker is correct on 2 of 2 examples and another on 40 of 100. Should global accuracy be closer to 40% or 100%?

Sum the numerators and denominators to get 42 / 102, about 41.18%. Averaging the two percentages gives 70% because it assigns the two-row worker the same weight as the hundred-row worker.

Compute the unweighted mean of the two local accuracies and compare to the global value.

The simple mean is 70 percent. The actual accuracy is 42 divided by 102, about 41.18 percent. The small perfect shard was overweighted.

Which pair should ranks sum for global MAE?|Absolute error sum and count|Local medians and rank IDs|Local means and variances only

Sum absolute residuals and divide by the number of evaluated observations.

PyTorch · All-reduce collective|https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.all_reduce
"""

import torch
import torch.distributed as dist


def aggregate(counts):
    total = counts.clone()
    if dist.is_initialized():
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
    return total[0] / total[1]


parts = torch.tensor([[2, 2], [40, 100]])
print("Unweighted", (parts[:, 0] / parts[:, 1]).mean())
print("Global", aggregate(parts.sum(0)))
