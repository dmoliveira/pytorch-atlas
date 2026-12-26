# Why would a graph separate two curved clouds?

Two interlocking crescents form a familiar clustering problem. A straight boundary between two centroids cuts through the crescents. Yet walking a short distance from a point usually keeps you on the same curve. A neighborhood graph can preserve that local structure even when the shape of each group is difficult to capture with a center.

Construct one vertex per observation. Connect nearby observations and give each connection a nonnegative weight. For an undirected graph let `A` be its symmetric adjacency matrix and `D` the diagonal matrix of weighted degrees. The unnormalized graph Laplacian is `L = D − A`. Applying L to a vector of vertex values compares each value with its neighbors.

A useful identity is `fᵀLf = Σ wᵢⱼ(fᵢ − fⱼ)²` when each undirected edge is counted once. A vector has low energy when strongly connected neighbors have similar values. The eigenvectors with the smallest eigenvalues provide coordinates that vary slowly along edges. Clustering these coordinates can follow a curved path through the original space.

## Evaluate two candidate signals on four vertices

Build an undirected graph with unit-weight edges between vertices 0 and 1 and between 2 and 3. For now there are no other edges. Compare signals that assign values to the four vertices.

| Signal | Difference on edge 0–1 | Difference on edge 2–3 | Energy |
| --- | --- | --- | --- |
| 1, 1, 1, 1 | 0 | 0 | 0 |
| 1, 1, −1, −1 | 0 | 0 | 0 |
| 1, −1, 1, −1 | 2 | 2 | 8 |

The first two signals are independent and both have zero energy. Any signal constant within each connected component is annihilated by L. Conversely, a zero sum of nonnegative edge energies forces equal values across every positive edge. Following paths makes each component constant. The number of independent zero-eigenvalue directions therefore equals the number of components.

### Quick check

Add one edge between vertices 1 and 2 with weight 0.25. What energy does the signal `[1, 1, −1, −1]` have now?

> Only the new edge crosses different signal values. Square the difference before multiplying by its weight.

**1**. The difference is two and the contribution is `0.25 × 4`. This signal no longer lies in the null space.

## Reconstruct the two-moons experiment

The lab links each of 240 samples to eight nearby neighbors. A nearest-neighbor relation can be directional. Taking the elementwise maximum with its transpose adds the reverse edge whenever either endpoint selected the other. The resulting adjacency is symmetric, which lets the program use `eigh` on the Laplacian.

An independent connected-component count gives two on the recorded graph. The two smallest eigenvalues are numerically zero. A printed negative zero reflects floating-point rounding. The corresponding two eigenvectors need not equal the two component indicators individually. Any orthonormal basis spanning that subspace gives identical row coordinates within each connected component.

The program fits k-means to raw points and to the two spectral coordinates. It uses the synthetic labels only for evaluation through the adjusted Rand score, which tolerates swapping cluster names. The recorded scores are about 0.23 and 1.0. The perfect second score depends on how well this graph separated the two curves.

## Connect the components with one weak edge

Increase the weight of the bridge in the four-vertex example and inspect the smallest eigenvalues. Predict how many zero eigenvalues remain after a positive bridge appears.

```python
import numpy as np

second = []
for bridge in [0., .01, 1.]:
    a = np.zeros((4, 4))
    for i, j, w in [(0, 1, 1.), (2, 3, 1.), (1, 2, bridge)]:
        a[i, j] = a[j, i] = w
    lap = np.diag(a.sum(1)) - a
    eig = np.linalg.eigvalsh(lap)
    second.append(eig[1])
    print(bridge, eig.round(5))
    np.testing.assert_allclose(lap @ np.ones(4), 0, atol=1e-12)
assert abs(second[0]) < 1e-10 and 0 < second[1] < second[2]
```

One weak bridge makes the graph connected, so only the global constant remains at zero. The second eigenvalue stays small because a signal can nearly separate the two pairs while paying little energy. A stronger bridge raises that cost on this graph.

## Scale the experiment to a large collection

A student converts a 100,000-vertex sparse graph to a dense float64 matrix before computing all eigenvectors. Estimate the storage of the Laplacian alone in decimal gigabytes. Propose a way to compute a handful of spectral coordinates, and name one graph-quality diagnostic.

> A dense matrix has one entry for every ordered pair. You need only a few eigenvectors near the bottom of the spectrum.

### Worked solution

The matrix contains ten billion entries at eight bytes each, giving 80 GB before eigenvectors and solver workspace. Keep the adjacency and Laplacian sparse and use an iterative symmetric eigensolver for the needed small eigenpairs. Check residual norms and account for the constant eigenvector. Examine connected-component counts and the distribution of neighbor distances across several neighborhood sizes. Isolated fragments and long cross-cluster edges can dominate the smallest eigenvectors.
