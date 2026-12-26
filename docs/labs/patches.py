"""Turn image patches into transformer tokens

A vision transformer starts by dividing an image into fixed-size patches and projecting each patch into an embedding. Implement the same operation twice. First extract all patches with unfold and apply one linear transformation. Then use a convolution whose kernel and stride both equal the patch width.

An image with three channels and spatial size 8 by 8 yields four nonoverlapping 4 by 4 patches. Prepend a learned class token, add one learned position vector per slot and pass the sequence through a transformer encoder. This is a forward-pass check of a miniature untrained model.

How many input coefficients does a single 4 by 4 RGB patch contain? What shape reaches the encoder at width 12 and batch size two?

Each RGB patch contains 4 × 4 × 3 = 48 coefficients. Four image tokens and one class token produce a sequence tensor of shape [2, 5, 12].

Reduce the patch width to two. Recompute the sequence length and the number of pairwise score entries per attention head.

There are sixteen image tokens and one class token. Each head now has 17² = 289 scores per image, up from 5² = 25. The code sizes the position table from the patch count. The encoder width stays fixed.

Why must stride equal kernel width for this patchification?|Adjacent patches should tile the image without overlap|It makes the projection matrix square|It eliminates the class token

For a divisible image with zero padding disabled, equal stride and kernel width visit each pixel exactly once.

Dosovitskiy et al. · An Image Is Worth 16x16 Words (2020)|https://arxiv.org/abs/2010.11929
"""

import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(23)
x = torch.randn(2, 3, 8, 8)
size, width = 4, 12
conv = nn.Conv2d(3, width, kernel_size=size, stride=size)
tokens = conv(x).flatten(2).transpose(1, 2)
flat = F.unfold(x, kernel_size=size, stride=size).transpose(1, 2)
direct = F.linear(flat, conv.weight.flatten(1), conv.bias)
torch.testing.assert_close(tokens, direct)
cls = nn.Parameter(torch.zeros(1, 1, width))
pos = nn.Parameter(torch.randn(1, tokens.size(1) + 1, width) * 0.02)
seq = torch.cat((cls.expand(len(x), -1, -1), tokens), dim=1) + pos
encoder = nn.TransformerEncoderLayer(
    width, nhead=3, dim_feedforward=24, batch_first=True, dropout=0.0
)
representation = encoder(seq)[:, 0]
print(
    "patches",
    list(flat.shape),
    "sequence",
    list(seq.shape),
    "class",
    list(representation.shape),
)
assert seq.shape == (2, (8 // size) ** 2 + 1, width)
