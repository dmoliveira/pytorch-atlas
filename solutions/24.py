"""Aggregate directed messages without a dense matrix

Write mean_messages(features, edges) for an [N, D] floating tensor of node features and a long tensor [2, E] of source and destination indices on the same device. Return the mean of incoming source features for each destination. Count every edge, including duplicates and self-loops. Return zero for an isolated node. Use O(ND + ED) storage or less and keep gradients.

Sum messages by destination into a fresh tensor. Count destination occurrences separately. Prevent a division by zero without inventing extra messages.

index_add combines repeated destinations. Each directed edge contributes one copy of its source, so two parallel edges count twice. A denominator of one for an empty destination leaves its zero sum intact. The same source can receive multiple gradient contributions when it sends several messages.
"""

import torch


def mean_messages(features, edges):
    src, dst = edges
    total = torch.zeros_like(features).index_add(0, dst, features[src])
    counts = torch.bincount(dst, minlength=features.size(0))
    return total / counts.clamp_min(1)[:, None]


def check(fn):
    h = torch.tensor(
        [[2.0, 4.0], [5.0, 1.0], [8.0, 7.0], [9.0, 1.0]], requires_grad=True
    )
    e = torch.tensor([[0, 0, 2, 1], [1, 1, 1, 2]])
    out = fn(h, e)
    torch.testing.assert_close(
        out, torch.tensor([[0.0, 0.0], [4.0, 5.0], [5.0, 1.0], [0.0, 0.0]])
    )
    g = torch.autograd.grad(out[1].sum(), h)[0]
    torch.testing.assert_close(
        g, torch.tensor([[2 / 3, 2 / 3], [0.0, 0.0], [1 / 3, 1 / 3], [0.0, 0.0]])
    )
    torch.testing.assert_close(
        fn(h, torch.empty(2, 0, dtype=torch.long)), torch.zeros_like(h)
    )
    torch.testing.assert_close(fn(h, torch.arange(4).repeat(2, 1)), h)


if __name__ == "__main__":
    check(mean_messages)
    print("Reference checks passed for mean_messages.")
