# Can a receiver decide which neighbor to trust?

A weather station sits between a sheltered valley and an exposed ridge. An average of nearby readings gives both environments the same influence at equal degree. An attention layer can learn unequal weights from the readings themselves. To understand what the model can learn we need to separate the choice of eligible senders from their relative influence.

First map every feature vector into a shared space using `z = x @ w`. A learned scoring rule compares a receiver with each sender. Mask out missing edges and normalize the remaining scores with a softmax along the sender axis. Finally use the resulting probabilities to average the transformed vectors. This is one graph attention head.

There are two routes by which a neighbor can affect the output. Its transformed vector supplies a value, and its score changes the normalization for all eligible values. A large coefficient alone cannot tell us how much the prediction would change if that observation disappeared. Removing a neighbor changes the others’ coefficients too.

## Recompute a local forecast after removing one sender

Consider one receiver with three possible senders. Choose scores with simple exponentials. The values are scalar wind speeds, so a weighted sum has the same units as a reading. An inaccessible fourth station has a very high raw score.

| Station | Score after masking | Exponential | Wind speed | Contribution |
| --- | --- | --- | --- | --- |
| Valley | 0 | 1 | 2 | 0.5 |
| Local | log 2 | 2 | 6 | 3 |
| Ridge | 0 | 1 | 10 | 2.5 |
| Distant | −∞ | 0 | 40 | 0 |

The denominator is four and the result is six. Remove the valley station and recompute. The new value is `(2 × 6 + 10) / 3 = 7.33` to two decimals. Simply subtracting the valley contribution would predict 5.5, changing the forecast in the opposite direction. The denominator matters even for a weak sender.

### Quick check

Return to the full table and remove only the local station. What is the new weighted mean of the two remaining eligible readings?

> Both remaining scores are zero. Each receives half of the new probability mass.

**6**. The mean of two and ten equals the original output. The largest original coefficient belonged to a value that already matched the combined forecast.

## Locate the mask in the computation

In the lab `edges` includes entries at index distance zero or one. The two projections `z @ left` and `z @ right` each produce one scalar per node. Giving them different singleton axes builds a matrix of pairwise sums. A leaky ReLU reduces the slope on negative inputs while preserving their order.

The mask replaces disallowed scores with negative infinity before normalization. That ensures every allowed row sums to one and forbidden entries contribute zero. The diagonal guarantees a valid sender even at an isolated node. A different data convention with empty rows needs an explicit fallback.

After the program adds ten to the last input, receiver two changes by roughly 2.40 and receiver three by 1.91 in Euclidean norm. The first two outputs stay fixed. Running a second layer would allow the change at node two to reach node one.

## Find a limitation of this scoring rule

Can two receivers reverse their preference between the same two senders? Keep both edges visible and move the receivers to opposite sides of the leaky ReLU threshold.

```python
import torch
from torch.nn.functional import leaky_relu

receiver = torch.tensor([-3., 2.])
sender = torch.tensor([0., 2.])
score = leaky_relu(receiver[:, None] + sender[None, :], 0.2)
weights = score.softmax(1)
print(score, weights)
assert weights.argmax(1).tolist() == [1, 1]
assert weights[0, 1] < weights[1, 1]
```

The second sender receives about 0.599 in the first row and 0.881 in the second. Adding the same receiver scalar to both sender scores and applying a strictly increasing function preserves the ranking. The receiver changes the concentration of probability here. A model that requires genuinely different rankings can use a score with an interaction, such as a dot product of a query with each key.

## Build two incompatible preferences

Two receivers must choose between keys `[1, 0]` and `[0, 1]`. Each needs to assign probability 0.75 to its own matching key. Construct queries for an unscaled dot-product softmax and decide whether the lab’s single additive head can match them.

> Two probabilities in the ratio three to one need a logit difference of log three.

### Worked solution

Use `[log 3, 0]` for the first query and `[0, log 3]` for the second. Each produces exponentials three and one in the desired order. The additive head supplies a single sender ranking across both receivers when they share the same candidates. It cannot invert that ranking with receiver offsets alone. Changing edge masks could change the winner by excluding a key, which would also remove the required quarter of the mass.
