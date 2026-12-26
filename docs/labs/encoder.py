"""Assemble a transformer block

Self-attention exchanges information among tokens. A feed-forward network transforms each token independently. Residual connections add the input back after each sublayer, so the main stream keeps a fixed width.

Two attention heads split width eight into four features per head. Here the input already represents positioned tokens. The encoder padding mask marks ignored keys with True. This convention differs from the Boolean allowed mask in functional scaled dot product attention.

The third token is marked as padding. If you add 50 to its coordinates, which outputs does the assertion require to stay unchanged?

The first and second queries cannot read the third key or value. Their outputs must match the original run. A key padding mask does not automatically zero the output at a padded query, so the assertion deliberately compares only the first two positions.

Change only the padded token and verify the two real outputs remain unchanged. Why discard the final output before pooling?

A masked key cannot influence the real queries. The padded query can still read real keys, so its own output need not be zero. Average only valid positions.

Which head count divides a width of eight evenly?|4|3|5

Each head gets an equal slice of the model dimension in this implementation.

PyTorch · Transformer encoder layers|https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html
"""

import torch
from torch import nn

torch.manual_seed(2)
block = nn.TransformerEncoderLayer(
    8, 2, dim_feedforward=16, batch_first=True, dropout=0.0
).eval()
x = torch.randn(1, 3, 8)
pad = torch.tensor([[False, False, True]])
y = block(x, src_key_padding_mask=pad)
changed = x.clone()
changed[:, 2] += 50
z = block(changed, src_key_padding_mask=pad)
print(y[:, :2].mean(1))
torch.testing.assert_close(y[:, :2], z[:, :2])
