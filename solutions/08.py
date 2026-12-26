"""Rank only unseen items

Implement recommend(user, items, seen, k). The user vector has shape [D], the item matrix has shape [N, D] and seen is a set of zero-based item IDs. Rank unseen items by descending dot product. Return a Python list of up to k IDs, preferring the lower ID on a tie. Accept k = 0 and empty candidate sets. All inputs are finite and k is nonnegative.

Filtering the catalogue first prevents an excluded item from taking up a top-k slot. Negate the score in an ascending tuple sort.

A score of zero may beat a negative match, so replacing seen scores with zero is unsafe. The item ID provides a deterministic secondary key. This exhaustive scan is a useful oracle when evaluating approximate retrieval on a small catalogue.
"""

import torch


def recommend(user, items, seen, k):
    scores = (items @ user).tolist()
    candidates = [i for i in range(len(scores)) if i not in seen]
    return sorted(candidates, key=lambda i: (-scores[i], i))[:k]


def check(fn):
    q = torch.tensor([1.0, -1.0])
    x = torch.tensor([[10.0, 1.0], [-1.0, 1.0], [0.0, 2.0], [1.0, 7.0]])
    assert fn(q, x, {0}, 2) == [1, 2], (
        "Exclude seen items even when every remaining score is negative."
    )
    assert fn(q, x, {1, 3}, 9) == [0, 2]
    assert fn(q, x, {0, 1, 2, 3}, 1) == []
    assert fn(q, x, set(), 0) == []
    assert fn(q, x, set(), 4) == [0, 1, 2, 3], (
        "Resolve equal scores in ascending ID order."
    )
    assert fn(-q, x, {1}, 2) == [3, 2]


if __name__ == "__main__":
    check(recommend)
    print("Reference checks passed for recommend.")
