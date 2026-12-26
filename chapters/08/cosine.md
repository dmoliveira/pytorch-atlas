# Should a longer vector win a search?

A student searches for a short tutorial on sorting. A very long reference manual contains many related terms and a high-magnitude representation. A two-page example points almost exactly in the query’s direction but has a shorter representation. Which should rank first? The answer depends on whether magnitude carries useful signal or reflects document length and exposure.

For nonzero vectors `q` and `x`, their dot product equals `‖q‖ ‖x‖ cos(θ)`. Fixing the query leaves two ways for a positive candidate score to grow. The candidate can point closer to the query or have a larger norm. Dividing by both norms gives cosine similarity, which compares directions on a unit sphere.

The choice also affects deployment. If training relied on vector norms to encode confidence or popularity, normalizing only at search time changes the scoring rule. If vector length mostly measures an unwanted artifact, normalization may help. Check both on the same queries and relevance labels, separating frequent from rare items.

## Calculate the competing rankings

Take a query `q = [3, 4]` with length 5. Candidate A points along the first axis. Candidate B shares the query direction. Candidate C points exactly opposite the query.

| Item | Vector | Norm | Dot product | Cosine |
| --- | --- | --- | --- | --- |
| A | 10, 0 | 10 | 30 | 0.6 |
| B | 1.5, 2 | 2.5 | 12.5 | 1 |
| C | −3, −4 | 5 | −25 | −1 |

The raw dot product chooses A. After division by the lengths, B wins. The direction alone captures its exact alignment. The negative score for C matters too. Multiplying C by a positive constant increases its norm and makes its raw score even more negative. Its cosine remains −1.

For unit-length vectors `u` and `v`, expand the squared distance. The two squared norms contribute one each and the cross term contributes `−2u·v`. This gives `‖u − v‖² = 2 − 2u·v`. Maximizing cosine is therefore equivalent to minimizing Euclidean distance after unit normalization.

### Quick check

For the normalized query and normalized item A, what is the squared Euclidean distance?

> Insert the cosine from the table into the unit-vector distance identity. Keep the result squared.

**0.8**. The two unit vectors are `[0.6, 0.8]` and `[1, 0]`. Their coordinate differences square to 0.16 and 0.64.

## Explain the lab’s two index orders

The query in the program is already a unit vector on the first axis. A raw matrix product extracts the first coordinate of each candidate, giving 1, 2 and −1. Sorting in descending order puts index 1 first. Dividing the second candidate by its length reduces its first coordinate to `2 / √13`, about 0.555. The perfectly aligned first candidate now wins.

`normalize` operates along the row’s feature axis here. Normalizing down the catalog axis instead would make an item’s vector depend on which other items happen to be present. The final assertion compares all squared pairwise distances with the identity above. It is a useful check when changing the vector search implementation.

## Catch a zero vector in the catalog

An empty document receives the all-zero vector. Examine how the numerical normalization behaves and find which assumption behind the geometric identity breaks.

```python
import torch
from torch.nn.functional import normalize

q = torch.tensor([[1., 0.]])
items = torch.tensor([[0., 0.], [-1., 0.], [1., 0.]])
unit = normalize(items, dim=1)
score = (unit @ q.T).flatten()
distance = (unit - q).square().sum(1)
keep = items.norm(dim=1) > 0
print(score.tolist(), distance.tolist())
torch.testing.assert_close(distance[keep], 2 - 2 * score[keep])
assert distance[0] == 1 and 2 - 2 * score[0] == 2
```

The zero row stays zero under the numerical safeguard. Its computed dot product is zero, above the opposite vector’s score of −1. Geometrically it has no defined direction. A production system needs a policy for empty inputs, such as excluding invalid items or routing empty queries to a fallback. Track how often this policy fires.

## Decide where normalization belongs

A service ranks a fixed set of nonzero items by inner product. Every query is nonzero. An engineer normalizes only the query, then claims the ranking now matches cosine search. Determine what changes for a single query and what could change for a score threshold shared across queries.

> Treat the query norm as a constant for one ranked list. Consider two queries with very different lengths.

### Worked solution

Every score for the same query is divided by the same positive value. Relative order is unchanged, apart from numerical ties. Candidate norms still influence ranking. A shared threshold can accept a different number of results because the scale changes by query. To obtain cosine scores, normalize both query and item vectors under the same zero-vector policy. Rebuild or transform the indexed items and compare returned scores against a small exact calculation.
