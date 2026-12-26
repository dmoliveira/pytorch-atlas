"""Train a smoothed name generator

Write next_probs(names, alphabet, alpha). The first symbol in the alphabet is a reserved start and stop token. For every name add that token to both ends, count adjacent pairs, then add positive alpha to every possible transition. Return a float64 CPU tensor with source characters on rows and next characters on columns in alphabet order. Names use only nonreserved symbols.

A name of length n has n + 1 transitions after padding. An empty name contributes a direct boundary-to-boundary transition.

A shared boundary character lets the same table generate the first letter and decide when to stop. Divide each row by its own count after smoothing. Even a character absent from the sample then has a normalized uniform row.
"""

import torch


def next_probs(names, alphabet, alpha):
    ids = {c: i for i, c in enumerate(alphabet)}
    counts = torch.full((len(ids), len(ids)), float(alpha), dtype=torch.float64)
    for name in names:
        text = alphabet[0] + name + alphabet[0]
        for a, b in zip(text, text[1:]):
            counts[ids[a], ids[b]] += 1
    return counts / counts.sum(dim=1, keepdim=True)


def check(fn):
    p = fn(["ab", "aa"], ".ab", 1.0)
    target = torch.tensor(
        [[1 / 5, 3 / 5, 1 / 5], [1 / 3, 1 / 3, 1 / 3], [1 / 2, 1 / 4, 1 / 4]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(
        p, target, msg="Count both boundary edges and normalize each row separately."
    )
    q = fn([""], "#z", 0.5)
    torch.testing.assert_close(
        q, torch.tensor([[0.75, 0.25], [0.5, 0.5]], dtype=torch.float64)
    )
    unseen = fn([], "|ba", 0.2)
    torch.testing.assert_close(unseen, torch.full((3, 3), 1 / 3, dtype=torch.float64))
    repeated = fn(["bbb"], "|ab", 1.0)
    assert abs(repeated[2, 2].item() - 0.5) < 1e-10, "Count overlapping adjacent pairs."


if __name__ == "__main__":
    check(next_probs)
    print("Reference checks passed for next_probs.")
