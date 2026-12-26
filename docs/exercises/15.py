"""Exercise 15 · Pack overlapping GPT training windows

Implement windows(ids, context, stride) for a one-dimensional PyTorch long tensor, a positive context width and positive stride. Return two long tensors on the input device, each with shape [number_of_windows, context]. Pair each input token with the actual next token in the stream. Start at zero and discard any incomplete input-target pair. An undersized stream must return two empty matrices with the right width.

Hint — Every training example consumes context + 1 consecutive tokens. All but the last are inputs. All but the first are targets.
"""

import torch


class PendingExercise(Exception):
    pass


def windows(ids, context, stride):
    raise PendingExercise  # Replace this line with your implementation.


def check(fn):
    ids = torch.tensor([3, 8, 2, 7, 1, 6, 0])
    x, y = fn(ids, 3, 2)
    torch.testing.assert_close(x, torch.tensor([[3, 8, 2], [2, 7, 1]]))
    torch.testing.assert_close(
        y,
        torch.tensor([[8, 2, 7], [7, 1, 6]]),
        msg="Slide targets by one token, regardless of stride.",
    )
    a, b = fn(ids[:3], 3, 1)
    assert a.shape == b.shape == (0, 3) and a.dtype == b.dtype == ids.dtype
    single, target = fn(ids[:4], 3, 1)
    assert single.shape == (1, 3) and target.tolist() == [[8, 2, 7]]
    u, v = fn(ids[::2], 1, 1)
    assert u.tolist() == [[3], [2], [1]] and v.tolist() == [[2], [1], [0]]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(windows)
    except PendingExercise:
        print("Pending. Implement windows and run again.")
    else:
        print("Checks passed for windows. Add one test of your own.")
