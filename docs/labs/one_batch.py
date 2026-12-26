"""Overfit eight examples on purpose

Before launching a long run, freeze a handful of labeled examples. Turn off augmentation, dropout and weight decay. Can an overparameterized network memorize them? This inexpensive test exercises your data path, optimizer, loss and gradients with a known success condition.

Introduce one contradiction by giving the last example the same features as the first and the opposite label. A deterministic model must return the same logits for both. Perfect training accuracy is now mathematically impossible. Inspect inputs alongside labels before blaming the optimizer. Memorization alone cannot test whether the labels mean what you intended.

In the contradictory batch, how many of the eight labels can a deterministic model get right at most?

Seven. Identical inputs lead to identical predictions, so at least one member of the contradictory pair must be wrong.

Compute the smallest achievable mean cross-entropy when only the duplicated input is ambiguous. Compare it with the final loss.

The best prediction for that pair is an even split. Both examples cost log(2), so even if the six others cost zero, the mean is 2 log(2) divided by 8, about 0.1733.

If the clean batch reaches zero mistakes, what has the test established?|The implementation can fit these examples|Accuracy on unseen data will be high|Every label is correct

The check can expose broken optimization. It also happily memorizes a consistent but mislabeled batch.

Andrej Karpathy · A Recipe for Training Neural Networks (2019)|https://karpathy.github.io/2019/04/25/recipe/
"""

import torch
from torch import nn

torch.set_num_threads(1)
for conflict in (False, True):
    torch.manual_seed(8)
    x = torch.eye(8)
    y = torch.arange(8) % 2
    if conflict:
        x[-1] = x[0]
    model = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 2))
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    for _ in range(160):
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        hits = (model(x).argmax(1) == y).sum().item()
        print("conflict", conflict, "hits", hits, "loss", round(loss.item(), 4))
        assert hits == (7 if conflict else 8)
