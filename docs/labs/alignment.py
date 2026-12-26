"""Align a decoder with padded source words

An encoder can expose every source state to the decoder. For each output step combine a projected decoder query with a projected source key, apply tanh and reduce to a scalar score. This additive attention mechanism learns a compatibility function instead of directly taking a dot product.

The same batch can contain sequences of different lengths. Mask padded source positions before normalizing each query row. Perturb the padded states by a huge amount and verify the context stays unchanged. This untrained scorer demonstrates alignment mechanics. Its attention values do not represent a learned translation.

Two examples have four and two real source tokens. How many nonzero probabilities should each query row have for each example?

Four and two respectively. Each row normalizes its real source positions, while the two padded columns of the shorter input receive exactly zero.

Set one length to zero. What fails? Design a policy for empty input instead of accepting the result.

An entirely masked row has only negative infinities and ordinary softmax yields undefined values. Reject empty inputs before scoring, or assign a valid sentinel state and train the model with that convention.

Why apply the mask before softmax?|Valid positions then receive all probability mass|It shortens the input tensor|It shares parameters across languages

Zeroing the probabilities after normalization would leave a row sum below one unless you renormalized the remaining entries.

Bahdanau, Cho & Bengio · Neural Machine Translation by Jointly Learning to Align and Translate (2014)|https://arxiv.org/abs/1409.0473
"""

import torch
from torch import nn

torch.manual_seed(2)
source = torch.randn(2, 4, 5)
decoder = torch.randn(2, 3, 7)
lengths = torch.tensor([4, 2])
key, query, energy = nn.Linear(5, 8), nn.Linear(7, 8), nn.Linear(8, 1, bias=False)
valid = torch.arange(4)[None, :] < lengths[:, None]
assert valid.any(dim=1).all()


def align(src):
    hidden = (query(decoder)[:, :, None, :] + key(src)[:, None, :, :]).tanh()
    scores = energy(hidden).squeeze(-1)
    weights = scores.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)
    return weights, weights @ src


p, context = align(source)
altered = source.clone()
altered[~valid] = 10000
torch.testing.assert_close(align(altered)[1], context)
torch.testing.assert_close(p.sum(-1), torch.ones(2, 3))
print("short source", p[1].detach())
print("contexts", list(context.shape))
