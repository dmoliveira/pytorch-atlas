"""Rank a saved item above an unseen one

A reader saved an article but gave it no star rating. Bayesian personalized ranking learns from triples of user, observed item and unobserved item. It encourages a positive difference between the two scores by minimizing the negative log sigmoid of that difference, plus regularization.

Use four observed interactions and four explicit comparison items. Training success means those pairs are ordered correctly. An unobserved article may simply have received no exposure. For a real evaluation, split chronologically, exclude earlier interactions from the candidate list and assess future choices with a ranking metric.

Add five to all scores for one user. Should that user’s pairwise data loss move?

It stays the same. The added fives cancel when subtracting the scores of the two items belonging to that user.

Replace the first comparison item with the first positive item. Explain why this triple cannot teach a preference.

Its score difference is always zero. The data loss is log(2) and the two derivative contributions to the same item cancel. A sampler should exclude known positives from the pool of unobserved items.

Which transformation leaves every pairwise data term unchanged?|Adding a per-user offset to all item scores|Multiplying all scores by two|Swapping each positive and negative

The offset cancels in each difference. Scaling a difference changes the strength of the modeled preference.

Rendle et al. · BPR, Bayesian Personalized Ranking from Implicit Feedback (2009)|https://arxiv.org/abs/1205.2618
"""

import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(21)
torch.set_num_threads(1)
u, pos, neg = torch.tensor([[0, 0, 2], [0, 1, 3], [1, 2, 0], [1, 3, 1]]).T
user, item = nn.Embedding(2, 3), nn.Embedding(4, 3)
opt = torch.optim.Adam([user.weight, item.weight], lr=0.05)
for step in range(101):
    scores = user.weight @ item.weight.T
    gap = scores[u, pos] - scores[u, neg]
    penalty = 0.01 * (user.weight.square().mean() + item.weight.square().mean())
    loss = F.softplus(-gap).mean() + penalty
    if step in (0, 20, 100):
        print(step, "margins", [round(a, 2) for a in gap.tolist()])
    if step == 100:
        break
    opt.zero_grad()
    loss.backward()
    opt.step()
assert (gap > 0).all()
