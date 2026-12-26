"""Accumulate small batches

A batch may exceed available memory. Split it into smaller chunks, evaluate each chunk separately and accumulate its contribution to a shared gradient. Release the intermediate graph after each backward pass.

A mean over four samples is the sum of all four losses divided by four. Giving each chunk the same weight fails if the chunks have different lengths. Divide each sum by the total number of examples and update once. Batch-dependent layers can still behave differently.

Change the split to lengths 1 and 3. Replace sum divided by four with mean divided by two and explain the discrepancy.

The first observation then gets weight 1/2 instead of 1/4. Scale each chunk mean by its share of the full batch to restore equivalence.

When should gradients be cleared?|Before the first chunk of each update|After every chunk|Only at the end of training

Clearing inside the accumulation window discards earlier contributions.
"""

import torch

x = torch.arange(1.0, 5.0)
w = torch.tensor(0.0, requires_grad=True)
((w * x - 1) ** 2).mean().backward()
full = w.grad.clone()
w.grad = None
for chunk in x.split([1, 3]):
    (((w * chunk - 1) ** 2).sum() / len(x)).backward()
print(full, w.grad)
torch.testing.assert_close(full, w.grad)
