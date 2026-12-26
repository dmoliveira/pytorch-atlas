"""Broadcast without a loop

A batch of RGB images has axes batch, channel, height and width. To normalize red, green and blue separately, the channel constants must line up with axis one. Broadcasting compares dimensions from the right.

Two sizes are compatible when equal or when one is one. A plain vector of length three will silently target columns if the image happens to be three pixels wide. Make singleton dimensions explicit and test one pixel by hand.

How many entries does each channel mean affect? Predict the three values at batch 0, row 0, column 0.

Each of the three means applies to 2 batches × 4 rows × 5 columns = 40 entries. The input is one everywhere, so subtracting 1, 2 and 3 leaves 0, −1 and −2.

Set width to three. Compare x - means with x - means.view(1, 3, 1, 1) at pixel [0, :, 0, 0].

The first expression subtracts 1 from every channel of column zero. The second subtracts 1, 2 and 3 respectively. Both shapes look correct.

Which trailing shape applies a constant per channel to NCHW?|[C, 1, 1]|[C]|[1, 1, C]

Right alignment puts the two singleton axes over the spatial dimensions.

PyTorch · Broadcasting semantics|https://docs.pytorch.org/docs/stable/notes/broadcasting.html
"""

import torch

x = torch.ones(2, 3, 4, 5)
means = torch.tensor([1.0, 2.0, 3.0])
out = x - means.view(1, 3, 1, 1)
print(out.shape, out[0, :, 0, 0])
assert torch.equal(out[0, :, 0, 0], 1 - means)
