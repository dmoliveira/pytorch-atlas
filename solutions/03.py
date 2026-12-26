"""Pack variable-length requests

Write pad_requests(rows). Each row is a nonempty one-dimensional CPU tensor of integer IDs with dtype torch.long. Return a zero-padded batch and a boolean mask. Mark every original position True, including occurrences of the genuine ID 0. Keep the input order. The batch itself is nonempty.

Lengths are available before padding. Compare a row of positions against a column of lengths.

Padding changes the contents without changing the number of original tokens. For lengths [1, 3], position 1 is invalid in row zero and valid in row one, even if both cells contain zero. Separating validity from contents avoids losing a legitimate token.
"""

import torch


def pad_requests(rows):
    lengths = torch.tensor([len(row) for row in rows])
    batch = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    return batch, torch.arange(batch.size(1))[None, :] < lengths[:, None]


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
    check(pad_requests)
    print("Reference checks passed for pad_requests.")
