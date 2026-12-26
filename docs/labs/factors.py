"""Train a recommender

An interaction table has mostly missing entries. Give each user and item a short learned vector. Their dot product predicts an observed rating. Optimizing only observed pairs avoids treating every missing rating as a zero.

Many different embeddings can produce the same dot products. A small penalty discourages extreme vector lengths. With little data an excellent training fit says very little about a new pair. Hold out later interactions for a realistic ranking test.

How many user–item pairs appear in the loss? How many entries will the full score matrix show?

Six ratings supply prediction errors. Three users times four items gives twelve possible scores. The other six are estimates for unobserved pairs. A low error on the six known ratings gives little evidence about the missing ones.

Remove one observed pair from training and measure its error independently. Which problem occurs when the removed row is the only example for an item?

The item loses its direct supervision. For a cold item, start with content features or a documented fallback and evaluate that group separately.

How many embedding parameters for 100 users, 50 items and width 8?|1200|5000|40000

Storage scales with the sum of the two table sizes times the embedding width.

PyTorch · Embedding lookup tables|https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html
"""

import torch
from torch import nn

torch.manual_seed(4)
users, items = nn.Embedding(3, 2), nn.Embedding(4, 2)
u = torch.tensor([0, 0, 1, 1, 2, 2])
i = torch.tensor([0, 1, 1, 2, 2, 3])
r = torch.tensor([5.0, 2.0, 4.0, 1.0, 5.0, 3.0])
opt = torch.optim.Adam([users.weight, items.weight], lr=0.05)
for _ in range(150):
    pred = (users(u) * items(i)).sum(1)
    loss = (pred - r).square().mean() + 0.01 * (
        users.weight.square().mean() + items.weight.square().mean()
    )
    opt.zero_grad()
    loss.backward()
    opt.step()
print("Estimated scores", (users.weight @ items.weight.T).detach())
