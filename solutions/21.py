"""Turn an image batch into transformer patches

Write patchify(images, side) for a tensor [batch, channels, height, width]. Return [batch, number_of_patches, channels × side²]. Read nonoverlapping square patches from left to right, then top to bottom. Within one patch flatten each channel in row-major order before the next. Raise ValueError if side is nonpositive or any spatial axis is not divisible by it.

Split each spatial dimension into two axes, one for the patch’s location and one for the pixel’s offset. Move the two location axes together before flattening.

Reshaping into [B, C, rows, side, cols, side] separates positions from offsets. Permuting to [B, rows, cols, C, side, side] places the patch index before the flattened channel and pixel axes. A raw reshape alone groups adjacent memory locations and may mix patches.
"""

import torch


def patchify(images, side):
    b, c, h, w = images.shape
    if side <= 0 or h % side or w % side:
        raise ValueError("The patch grid must tile both image axes")
    grid = images.reshape(b, c, h // side, side, w // side, side)
    return grid.permute(0, 2, 4, 1, 3, 5).reshape(
        b, (h // side) * (w // side), c * side**2
    )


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
    check(patchify)
    print("Reference checks passed for patchify.")
