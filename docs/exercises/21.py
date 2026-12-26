"""Exercise 21 · Turn an image batch into transformer patches

Write patchify(images, side) for a tensor [batch, channels, height, width]. Return [batch, number_of_patches, channels × side²]. Read nonoverlapping square patches from left to right, then top to bottom. Within one patch flatten each channel in row-major order before the next. Raise ValueError if side is nonpositive or any spatial axis is not divisible by it.

Hint — Split each spatial dimension into two axes, one for the patch’s location and one for the pixel’s offset. Move the two location axes together before flattening.
"""

import torch


class PendingExercise(Exception):
    pass


def patchify(images, side):
    raise PendingExercise  # Replace this line with your implementation.


def check(fn):
    x = torch.arange(16).reshape(1, 2, 2, 4)
    expected = torch.tensor(
        [[[0, 1, 4, 5, 8, 9, 12, 13], [2, 3, 6, 7, 10, 11, 14, 15]]]
    )
    torch.testing.assert_close(
        fn(x, 2),
        expected,
        msg="Keep channels within each token and read patches across the row.",
    )
    y = torch.arange(32).reshape(2, 1, 4, 4)
    assert fn(y, 2)[1, 2].tolist() == [24, 25, 28, 29]
    torch.testing.assert_close(
        fn(x.transpose(2, 3), 1)[0, :, 0], torch.tensor([0, 4, 1, 5, 2, 6, 3, 7])
    )
    for side in (0, -1, 3, 4):
        try:
            fn(x, side)
        except ValueError:
            continue
        raise AssertionError("Reject invalid tiles without dropping border pixels.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(patchify)
    except PendingExercise:
        print("Pending. Implement patchify and run again.")
    else:
        print("Checks passed for patchify. Add one test of your own.")
