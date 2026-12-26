# How can a search engine compare a question with a passage it has never paired before?

A user types “wheel pedal” and expects a tutorial about riding a bicycle. The query and passage may share no words. A two-tower retrieval model learns one function that maps queries into a vector space and another that maps documents into the same width. A dot product scores compatibility. The two functions can use different input vocabularies and still learn a common representation.

The architectural benefit appears at query time. A candidate passage’s vector depends only on the passage and the document encoder. Compute those vectors ahead of time and store them in an index. A new request requires one query encoding and a vector search. A model that processes each query-passage pair jointly can inspect richer interactions but generally needs more work per candidate.

For training, place B known matching pairs in a batch. The matrix `Q Dᵀ` has B query rows and B document columns. Under a one-positive assumption the matching passage lies on the diagonal and the other columns act as in-batch negatives. This makes supervision efficient while also creating an assumption worth testing.

## Compute one row of the retrieval loss

A query has three candidate passages with logits `[log 2, log 6, log 2]`. Its correct answer occupies column one using zero-based indexing. Softmax gives probabilities by dividing the weights by ten.

| Passage column | Weight | Probability | Logit derivative |
| --- | --- | --- | --- |
| 0 | 2 | 0.2 | 0.2 |
| 1 | 6 | 0.6 | −0.4 |
| 2 | 2 | 0.2 | 0.2 |

The single-row loss is `−log(0.6)`, about 0.511 nats. Gradient descent raises the correct score and lowers the other two if the scores can vary independently. Through the dot products, the query gradient is the probability-weighted average of the document vectors minus the positive document vector. This gives a geometric picture of how a query learns which passages to approach.

### Quick check

If the correct passage weight stays six and both competing weights become one, what is the new probability of the correct passage?

> Sum all three revised weights. The correct item keeps the same numerator.

**0.75**. The denominator falls to eight. The loss improves even though the positive logit did not change.

## Track document IDs across training and serving

The lab turns each string into a bag of word counts. Query and passage vocabularies are constructed separately. Each linear tower produces four coordinates. The four-by-four score matrix is trained with target IDs `[0, 1, 2, 3]` because matching pairs start in the same order.

At evaluation the document cache is deliberately permuted. The vector at cache row zero belongs to original document two. `argmax(1)` produces a cache position, and `order[row]` translates it back to a stable document index. The assertion tests that full mapping. A perfect fit to four pairs is a wiring test. To handle new text, save each learned vocabulary order and define how unknown words are represented. Rebuilding the vocabulary on an incoming query would change coordinate meanings.

## Give the model two correct passages

Two candidates contain equally valid answers and receive identical scores. Compare cross-entropy with one labeled target against the loss for assigning probability to either valid answer. Keep one irrelevant competitor.

```python
import math
import torch

logits = torch.tensor([4., 4., 0.], dtype=torch.float64)
logp = logits.log_softmax(0)
single = -logp[0]
either = -torch.logsumexp(logp[:2], 0)
print(single.item(), either.item())
assert single > math.log(2) and either < .01
torch.testing.assert_close(single - either, logits.new_tensor(math.log(2)))
```

The model puts almost all probability on the two good passages. A one-answer loss still exceeds log two because each matching item competes with the other. Summing probability across the valid set removes that penalty here. This objective rewards finding any good answer. A goal of ranking all relevant items highly may call for a different loss and evaluation.

## Plan an index migration

The query tower and document tower were trained together again. Their output width is unchanged. A team wants to deploy the new query encoder against the old document index while rebuilding overnight. What can go wrong even if both versions achieved the same offline scores?

> Imagine both newly trained towers applying the same rotation to every previous vector. Compare matched and mixed dot products.

### Worked solution

A common orthogonal rotation preserves dot products within the new pair of towers. Pairing a rotated query with an old document can change every score. Equal dimensions establish that the multiplication is possible, while compatibility needs empirical evidence. Version both encoders, token mappings, normalization settings, document IDs and the index together. Build and validate the new cache alongside the old one, compare representative queries and switch the matched components as a unit. Maintain a paired rollback path.
