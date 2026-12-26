# What can a saved item tell us about an unseen one?

A reader saves a tutorial but leaves no star rating. We know something about a choice and very little about the reader’s absolute satisfaction. A pairwise recommender forms a training triple containing the reader, a saved item and a comparison item. The learning signal asks for the saved item to rank higher.

Let `s(u,i)` be a score for user u and item i. Define a gap `g = s(u,positive) − s(u,comparison)`. A positive gap represents the desired order. A logistic preference model gives that order probability `sigmoid(g)` and negative log likelihood `softplus(−g) = log(1 + exp(−g))`. The smooth form supplies a training signal even before the order is correct.

The comparison item is often merely unobserved. It may never have appeared on the reader’s screen. Sampling it as a negative is a modeling decision. A model trained mainly on easy comparisons against obscure items can do well on those triples while failing to order the popular items competing for the first few positions.

## Compute the incentive to repair a ranking

Differentiate the loss with respect to the gap. The derivative is `sigmoid(g) − 1`. It is negative for every finite gap, with the largest magnitude when the preferred item is far behind. The derivative for the positive score is the same value. The comparison score receives its opposite.

| Gap | Preference probability | Loss in nats | Gap derivative |
| --- | --- | --- | --- |
| −2 | 0.119 | 2.127 | −0.881 |
| 0 | 0.500 | 0.693 | −0.500 |
| 2 | 0.881 | 0.127 | −0.119 |

A tie still provides a useful gradient if the two scores come from distinct items. Subtracting a negative derivative raises the positive score. Subtracting a positive derivative lowers the competitor. Once the ordering is comfortably correct the incentive weakens. The data term alone can still prefer ever larger gaps when all comparisons are consistent.

### Quick check

A saved item currently scores −1 and the comparison item scores 2. What is the signed gap used by the loss?

> Subtract the comparison score from the saved score in that order. A negative value means a ranking error.

**-3**. The saved item is behind by three. A common shift of both scores would preserve that gap.

## Decode the margin vector in the lab

The script transposes the list of triples into user, positive and negative index arrays. The complete score table has two users and four items. Paired advanced indexing extracts the requested positive and comparison scores for each triple. The subtraction therefore yields four gaps, one per comparison.

The first recorded vector includes two negative gaps. By step 20 all four are positive. A squared-magnitude penalty also discourages the embedding tables from growing indefinitely. Changing every item score for one user by a common constant would cancel in the data term. Changing the underlying embeddings can still change the penalty, so distinguish a statement about the ranking loss from one about the full objective.

The final assertion checks the four supplied preferences. It cannot establish the correct order between two items never directly compared, or performance on users with no known interactions. Keep separate evaluation triples from later decisions.

## Contrast a score tie with a repeated item

Use the same numerical score for two distinct items, then use one item on both sides of a comparison. Each case gives a zero gap. Predict whether the gradients match.

```python
import torch
from torch.nn.functional import softplus

scores = torch.tensor([1., 1.], requires_grad=True)
distinct = softplus(scores[1] - scores[0])
repeated = softplus(scores[0] - scores[0])
g1, = torch.autograd.grad(distinct, scores)
g2, = torch.autograd.grad(repeated, scores)
print(distinct.item(), g1.tolist(), g2.tolist())
torch.testing.assert_close(distinct, repeated)
torch.testing.assert_close(g1, torch.tensor([-.5, .5]))
assert g2.count_nonzero() == 0
```

The same item produces two paths into the same parameter with opposite signs. They cancel. Two distinct items start at the same value but can move apart. Inspect the sampler for duplicate IDs or aliases when a batch contains many tied comparisons with little gradient.

## Identify an impossible preference cycle

For one user the training set asks for A above B, B above C and C above A. Show why no fixed scalar scoring function can make all three gaps strictly positive. Suggest how a time-dependent recommender might explain the observations.

> Add the three requested score differences. Check which terms survive.

### Worked solution

The sum `(A − B) + (B − C) + (C − A)` is zero. Three strictly positive numbers cannot sum to zero. A static ranker must compromise. Check whether the comparisons came from different sessions, budgets or exposure contexts. A user may prefer a beginner tutorial early and more advanced material later. Include context available at recommendation time or evaluate a session-specific model. If the cycle comes from inconsistent labels, quantify that conflict before increasing model capacity.
