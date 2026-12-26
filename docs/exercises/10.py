"""Exercise 10 · Budget the input batch

Write capacity(free_bytes, reserved_bytes, shape, dtype) to choose the largest number of complete dense input examples that fit. shape is the tuple of positive dimensions for one sample. Determine bytes per element from torch.dtype without allocating a full sample. Return zero when the reserve exceeds the available bytes. Support a scalar shape ().

Hint — Query element_size() on a zero-length tensor. Use integer division to avoid rounding a fraction up to a batch you cannot store.
"""

import torch


class PendingExercise(Exception):
    pass


def capacity(free_bytes, reserved_bytes, shape, dtype):
    raise PendingExercise  # Replace this line with your implementation.


def check(fn):
    assert fn(1000, 40, (3, 4, 5), torch.float32) == 4, (
        "The sample occupies 60 × 4 bytes."
    )
    assert fn(999, 40, (3, 4, 5), torch.float16) == 7, "Discard partial examples."
    assert fn(8, 9, (1,), torch.uint8) == 0
    assert fn(17, 1, (), torch.float64) == 2
    assert fn(2**53 + 3, 0, (1,), torch.uint8) == 2**53 + 3


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(capacity)
    except PendingExercise:
        print("Pending. Implement capacity and run again.")
    else:
        print("Checks passed for capacity. Add one test of your own.")
