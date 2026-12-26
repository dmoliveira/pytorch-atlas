"""Find a second view among distractors

Make two noisy views of each of four examples. Normalize the feature vectors to unit length. A contrastive objective asks each view to find its partner among the remaining seven candidates. The central bookkeeping problem is distinguishing the other view of the same object from the anchor itself.

Arrange the first four views together and the second four together. The partner index is a circular shift by four. Mask the diagonal and scale cosine similarities by a temperature before computing cross-entropy. This isolates the loss used in SimCLR on hand-built features, without training a vision encoder.

What is the loss per anchor if all eight embeddings collapse to the same nonzero vector?

All seven alternatives are equally likely after masking the anchor. The loss is −log(1/7) = log(7), about 1.946 nats.

Interleave original and augmented views. Which partner-index rule replaces the shift by four?

For pairs in successive rows, even rows pair with the next row and odd rows pair with the previous row. Flipping the least significant bit of the index implements exactly this permutation. Update feature order and labels together.

Why exclude the diagonal of the similarity matrix?|An anchor is trivially identical to itself|It contains all the intended positive pairs|A cosine similarity cannot equal one

The task is to match a separate view. Treating the anchor as a competitor spends probability on a vacuous match.

Chen et al. · A Simple Framework for Contrastive Learning of Visual Representations (2020)|https://arxiv.org/abs/2002.05709
"""

import math

import torch
from torch.nn import functional as F

torch.manual_seed(5)
n = 4
base = torch.eye(n)
views = torch.cat([base + 0.1 * torch.randn_like(base) for _ in range(2)])
partner = (torch.arange(2 * n) + n) % (2 * n)


def loss(x, temp):
    z = F.normalize(x, dim=1)
    raw = z @ z.T / temp
    score = raw.masked_fill(torch.eye(2 * n, dtype=torch.bool), -torch.inf)
    return F.cross_entropy(score, partner)


for temp in (0.1, 0.5, 1.0):
    print("temperature", temp, "loss", round(loss(views, temp).item(), 4))
collapsed = loss(torch.ones_like(views), 0.1)
print("collapsed", round(collapsed.item(), 4))
torch.testing.assert_close(collapsed, torch.tensor(math.log(2 * n - 1)))
