"""Exercise 03 · Pack variable-length requests

Write pad_requests(rows). Each row is a nonempty one-dimensional CPU tensor of integer IDs with dtype torch.long. Return a zero-padded batch and a boolean mask. Mark every original position True, including occurrences of the genuine ID 0. Keep the input order. The batch itself is nonempty.

Hint — Lengths are available before padding. Compare a row of positions against a column of lengths.
"""

import torch


class PendingExercise(Exception):
    pass


def pad_requests(rows):
    raise PendingExercise  # Replace this line with your implementation.


def check(fn):
    pack, valid = fn([torch.tensor([0]), torch.tensor([5, 0, 2]), torch.tensor([7, 4])])
    torch.testing.assert_close(pack, torch.tensor([[0, 0, 0], [5, 0, 2], [7, 4, 0]]))
    torch.testing.assert_close(
        valid,
        torch.tensor([[True, False, False], [True, True, True], [True, True, False]]),
        msg="Validity depends on the row length, even when the first ID is 0.",
    )
    ids = [torch.tensor([0, 0])]
    packed, mask = fn(ids)
    assert mask.dtype == torch.bool and mask.all() and packed.shape == (1, 2)
    _, valid = fn([torch.tensor([4]), torch.tensor([1])])
    assert valid.shape == (2, 1) and valid.all()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(pad_requests)
    except PendingExercise:
        print("Pending. Implement pad_requests and run again.")
    else:
        print("Checks passed for pad_requests. Add one test of your own.")
