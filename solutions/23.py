"""Keep duplicate positives out of the negative pool

Implement multi_positive(logits, ids). The square [N, N] floating tensor contains query-to-item scores for a nonempty batch. The long vector ids gives the matching item ID for each query and column. For each query, sum the softmax probability of every column with the same ID. Return the mean negative log of that mass. Stay finite under extreme logits and preserve gradients.

The desired quantity is log of the full partition function minus log of the partition function restricted to the positive columns. Use logsumexp twice.

When an item appears twice, both occurrences earn credit. Diagonal-only cross-entropy would ask each query to suppress another correct occurrence. Every row has at least its diagonal positive. Masking the other columns with negative infinity therefore leaves a finite positive partition for finite scores.
"""

import math

import torch


def multi_positive(logits, ids):
    same = ids[:, None] == ids[None, :]
    positive = logits.masked_fill(~same, -torch.inf).logsumexp(dim=1)
    return (logits.logsumexp(dim=1) - positive).mean()


def check(fn):
    x = torch.zeros(3, 3, requires_grad=True)
    loss = fn(x, torch.tensor([8, 8, 2]))
    assert loss.ndim == 0
    assert abs(loss.item() - (2 * math.log(1.5) + math.log(3)) / 3) < 1e-6, (
        "Both copies of item 8 are correct for the first two rows."
    )
    g = torch.autograd.grad(loss, x)[0]
    assert g[0, 1] < 0 and g[0, 2] > 0
    huge = torch.tensor([[-2000.0, 3000.0], [10000.0, -20.0]])
    torch.testing.assert_close(
        fn(huge, torch.arange(2)),
        torch.nn.functional.cross_entropy(huge, torch.arange(2)),
    )
    assert abs(fn(huge, torch.tensor([1, 1])).item()) < 1e-5


if __name__ == "__main__":
    check(multi_positive)
    print("Reference checks passed for multi_positive.")
