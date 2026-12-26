"""Index vectors with FAISS

Exhaustive search compares a query with every embedding. FAISS IndexFlatIP stores dense vectors and returns exact top inner products. A flat index is a useful correctness reference before trading recall for latency.

Use contiguous float32 rows and keep a mapping from row numbers to stable product IDs. Normalize both sides for cosine. Test scores against direct matrix multiplication. Equal scores can have different valid tie orders.

Two queries each ask for three neighbors. What shapes do the ID and score arrays have, and which score should come first?

Both arrays have shape [2, 3]. IndexFlatIP returns the largest inner products first. With unit-length vectors these are cosine similarities. For each query the first column should match the maximum of one row of the dense product.

Increase the catalog to 10000 and time build separately from query. Estimate raw storage for one million 128-dimensional vectors.

One million times 128 times four bytes is 512 MB in decimal units, before IDs and index overhead. Measure a warm query batch separately from construction.

Which result should an exact cosine index match?|Top normalized dot products|Largest vector norms|First inserted rows

IndexFlatIP computes inner products, so unit vectors give cosine scores.

FAISS · Build and search a vector index|https://github.com/facebookresearch/faiss/wiki/Getting-started
"""

import faiss
import numpy as np

rng = np.random.default_rng(9)
x = rng.normal(size=(1000, 16)).astype("float32")
q = rng.normal(size=(2, 16)).astype("float32")
faiss.normalize_L2(x)
faiss.normalize_L2(q)
index = faiss.IndexFlatIP(16)
index.add(x)
scores, ids = index.search(q, 3)
print(ids, scores)
np.testing.assert_allclose(scores, np.sort(q @ x.T)[:, -3:][:, ::-1], atol=1e-5)
