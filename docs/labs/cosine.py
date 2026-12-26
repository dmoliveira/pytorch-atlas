"""Choose a similarity metric

A query vector points toward an item in embedding space. Dot product rewards both alignment and length. Cosine similarity divides out length. The choice changes which items surface when norms reflect popularity or confidence.

For unit vectors, squared Euclidean distance is 2 − 2 times their dot product. Sorting by smallest squared distance then agrees with sorting by largest similarity. Check zero vectors explicitly when a missing representation is possible.

The query is [1, 0]. Which wins by dot product, [1, 0] or [2, 3]? Does normalization change the winner?

The dot products are 1 and 2, so the second wins. After normalization, the scores become 1 and 2 / √13, about 0.555. The first vector points in exactly the query direction.

Scale the second candidate by ten. Compare both rankings and identify the winner.

The first candidate stays best by cosine. The second wins by raw dot product and its lead grows with scale.

What makes cosine and dot product equal for each pair?|Unit normalization of both vectors|Adding the same offset|Doubling both norms

When both norms are one, dividing by their product leaves the dot product unchanged.

FAISS · Inner product, cosine and L2 distance|https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances
"""

import torch
from torch.nn.functional import normalize

q = torch.tensor([[1.0, 0.0]])
x = torch.tensor([[1.0, 0.0], [2.0, 3.0], [-1.0, 0.0]])
print("dot", (q @ x.T).argsort(descending=True))
u, v = normalize(q), normalize(x)
s = u @ v.T
print("cosine", s.argsort(descending=True))
torch.testing.assert_close(torch.cdist(u, v).square(), 2 - 2 * s)
