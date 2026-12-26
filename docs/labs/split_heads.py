"""Split, mask and reunite attention heads

A single matrix multiplication can produce query, key and value features for all heads at once. Split its last dimension into three blocks, then reshape each block into heads. Move the head axis ahead of time so that a batched product compares tokens within one head at a time.

A triangular mask prevents the first position from borrowing information from later tokens. Test this by perturbing the final token and observing the prefix. Then compare a hand-written implementation with PyTorch scaled dot-product attention. Transpose back before concatenating heads or the batch will silently scramble token positions.

With embedding width 12 and three heads, what number divides each head's raw scores?

Each head has four channels, so divide by √4 = 2. Using the full embedding width would reduce score differences too much.

Try four heads at width 12. Predict the new query shape and change in attention scaling.

The query shape becomes [2, 4, 5, 3]. Divide by the square root of three instead of two. Output width stays 12. Keeping the projection fixed changes how its features are grouped.

After splitting, what are the final two axes of the score tensor?|Query time and key time|Head count and channel width|Vocabulary and batch

Every query token compares its feature vector with every key vector. The dot product contracts the per-head feature dimension.

Vaswani et al. · Attention Is All You Need (2017)|https://arxiv.org/abs/1706.03762
"""

import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(11)
batch, time, width, heads = 2, 5, 12, 3
depth = width // heads
project = nn.Linear(width, 3 * width, bias=False)
mix = nn.Linear(width, width, bias=False)


def attend(x):
    blocks = project(x).chunk(3, dim=-1)
    q, k, v = [t.reshape(batch, time, heads, depth).transpose(1, 2) for t in blocks]
    scores = q @ k.transpose(-1, -2) / depth**0.5
    mask = torch.ones(time, time, dtype=torch.bool).tril()
    p = scores.masked_fill(~mask, -torch.inf).softmax(-1)
    z = p @ v
    torch.testing.assert_close(
        z, F.scaled_dot_product_attention(q, k, v, is_causal=True)
    )
    return mix(z.transpose(1, 2).reshape(batch, time, width))


x = torch.randn(batch, time, width)
y = attend(x)
x[:, -1] += 10
delta = (attend(x) - y).abs()
print("per-token changes", delta.detach().amax(dim=(0, 2)))
assert delta[:, :-1].max() < 1e-5 and delta[:, -1].max() > 0.01
