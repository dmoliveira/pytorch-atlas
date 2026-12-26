"""Identify who shares a normalization statistic

A prediction changes when another example joins the batch. Is this a bug? For a two-dimensional feature matrix, training-mode BatchNorm estimates one mean and variance per column. LayerNorm over the feature width computes a separate pair for each row. They couple different examples and features.

Turn off affine parameters and implement both operations with elementary reductions. PyTorch uses the biased variance for training normalization. BatchNorm also updates running statistics by default. Switch to evaluation mode to freeze them and repeat the perturbation test. A model can still depend on earlier training batches through these stored statistics.

Change only the last row by a large amount. Which normalization can alter the first row in training mode?

Training-mode BatchNorm pools across examples. LayerNorm over the feature width touches only values within each row.

Add ten to every feature of just the first row. Which transformation cancels this offset in that row?

LayerNorm subtracts the row mean, which also rises by ten. Its centered row and variance are unchanged. Column means in BatchNorm absorb only a fraction of the shift.

Which axes does LayerNorm(3) reduce for a tensor of shape [5, 3]?|The last axis within each row|All five samples per column|Both axes together

The normalized shape specifies the trailing dimensions of each independent normalization group.

Ioffe & Szegedy · Batch Normalization (2015)|https://arxiv.org/abs/1502.03167
"""

import torch
from torch import nn

x = torch.tensor([[1.0, 2.0, 5.0], [4.0, 2.0, 1.0], [3.0, 7.0, 3.0]])
altered = x.clone()
altered[-1] += 100
bn = nn.BatchNorm1d(3, affine=False)
ln = nn.LayerNorm(3, elementwise_affine=False)
for axis, layer in [(0, bn), (1, ln)]:
    centered = x - x.mean(axis, keepdim=True)
    manual = centered / (x.var(axis, correction=0, keepdim=True) + layer.eps).sqrt()
    torch.testing.assert_close(layer(x), manual)
    change = (layer(altered)[0] - layer(x)[0]).abs().max().item()
    print(type(layer).__name__, "first-row shift", round(change, 4))
    assert (change > 0.01) == (axis == 0)
bn.eval()
torch.testing.assert_close(bn(altered)[0], bn(x)[0])
print("frozen statistics pass")
