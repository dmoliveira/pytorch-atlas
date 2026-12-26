"""Rename the nodes without changing the graph

Graph storage uses row indices, yet changing those indices should not change a physical prediction. A node-level function is permutation equivariant when relabeling inputs produces the same relabeling of outputs. A graph-level function can be invariant when a final sum washes out that order.

Reorder both axes of the adjacency matrix and the rows of the feature matrix. Keep the feature columns fixed. A shared linear map and a pointwise activation commute with this row permutation. As a negative control, reorder only the features, which attaches them to different nodes.

After a permutation, should the first output row equal the original first row or the row selected by the first permutation index?

The first output follows the first permutation index. Here it matches the old row at index 2, which was the third node.

Append the current row number as a new feature after each reordering. Why can this break the test?

The row number is tied to storage order. Recomputing it after the permutation changes the node’s features. If a stable external identifier is genuinely needed, it must travel with the node just like any other feature.

Which reduction gives an order-independent graph vector?|Sum over all node rows|Take row zero|Concatenate rows in input order

Permutations preserve the multiset of rows. Their sum is invariant up to numerical roundoff.

Bronstein et al. · Geometric Deep Learning (2021)|https://arxiv.org/abs/2104.13478
"""

import torch

torch.manual_seed(12)
a = torch.tensor(
    [
        [1.0, 1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 1.0],
    ]
)
x, w = torch.randn(4, 3), torch.randn(3, 2)


def layer(edges, features):
    return (edges @ features @ w).tanh()


p = torch.tensor([2, 0, 3, 1])
original = layer(a, x)
permuted = layer(a[p][:, p], x[p])
torch.testing.assert_close(permuted, original[p])
torch.testing.assert_close(permuted.sum(0), original.sum(0))
wrong = layer(a, x[p])
print("consistent error", (permuted - original[p]).abs().max().item())
print("features only", round((wrong - original[p]).abs().max().item(), 3))
assert not torch.allclose(wrong, original[p])
