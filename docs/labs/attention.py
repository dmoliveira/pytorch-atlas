"""Compute attention by hand

A query scores each key by a dot product. Divide by the square root of the key width to control score scale, then normalize across keys. The resulting weights mix value vectors, so each output has the value width.

For autoregressive prediction a token must never use future keys. Before softmax, assign forbidden entries negative infinity. The diagonal remains visible so every row has at least one allowed key. Inspect the first output to verify causality.

With four causal tokens, how many entries in the 4 × 4 attention matrix must be zero? What is the first row?

The lower triangle including the diagonal contains 1 + 2 + 3 + 4 = 10 allowed entries. The remaining six are masked. Only the first key is visible to the first query, giving [1, 0, 0, 0].

Replace the final value vector with a huge number. Which earlier outputs should move?

None of the earlier rows can access the last column. The last output changes according to its self-attention weight.

Which dimension should sum to one in a query-by-key matrix?|Keys within each query|Queries within each key|Embedding features

Softmax over the last dimension creates one probability distribution per query.

PyTorch · Scaled dot-product attention|https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
"""

import torch
from torch.nn.functional import scaled_dot_product_attention

torch.manual_seed(7)
q, k, v = torch.randn(3, 1, 1, 4, 8)
scores = q @ k.transpose(-1, -2) / 8**0.5
allowed = torch.ones(4, 4, dtype=torch.bool).tril()
p = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
print(p[0, 0])
torch.testing.assert_close(p @ v, scaled_dot_product_attention(q, k, v, is_causal=True))
