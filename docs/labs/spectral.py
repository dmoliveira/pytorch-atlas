"""Separate two moons with a graph

Two interlocking crescents challenge algorithms that partition space by the nearest center. Build an undirected graph from local neighbors. The unnormalized graph Laplacian is degree minus adjacency. Its quadratic form charges a high cost when neighboring nodes receive very different coordinates.

The smallest eigenvectors minimize this cost under orthogonality constraints. Use two of them as coordinates for clustering. Count connected components first. A graph with two disconnected moons has two zero eigenvalues, and eigenvectors may rotate within that subspace. Compare labels only after fitting, using the adjusted Rand index to ignore arbitrary cluster numbering.

What happens to a constant vector when multiplied by the Laplacian?

The zero vector. The degree term at a node equals the sum of the matching row of the adjacency matrix, so their contributions cancel.

Increase the neighbor count to 80. Inspect connected components, the second eigenvalue and the clustering score. Why can too many neighbors hurt?

Extra edges create shortcuts across the gap. Once the graph is connected only one zero eigenvalue remains. A smooth coordinate may then separate the broad left and right sides instead of following the crescents.

Why avoid comparing cluster IDs directly to class labels?|Cluster numbers can be permuted freely|The eigenvectors contain labels|Distances require sorted observations

Swapping cluster zero and one preserves every pairwise grouping. Adjusted Rand compares those groupings and corrects for chance.

von Luxburg · A Tutorial on Spectral Clustering (2007)|https://arxiv.org/abs/0711.0189
"""

import numpy as np
from scipy.sparse.csgraph import connected_components, laplacian
from sklearn.cluster import KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import kneighbors_graph

x, labels = make_moons(n_samples=240, noise=0.04, random_state=5)
edges = kneighbors_graph(x, n_neighbors=8, include_self=False)
edges = edges.maximum(edges.T)
L = laplacian(edges).toarray()
values, vectors = np.linalg.eigh(L)
parts = connected_components(edges, directed=False, return_labels=False)
print("components", parts, "eigenvalues", values[:4].round(5))
assert (np.abs(values) < 1e-8).sum() == parts
for name, features in [("raw", x), ("spectral", vectors[:, :2])]:
    predicted = KMeans(2, n_init=10, random_state=3).fit_predict(features)
    print(name, "adjusted Rand", round(adjusted_rand_score(labels, predicted), 3))
