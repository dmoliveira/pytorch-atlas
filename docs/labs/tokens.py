"""Encode text and position

A token ID is a lookup key. Adjacent integers need not represent related words. Learn a vector per vocabulary entry and add a position vector so two occurrences of the same token can play different roles.

This whitespace tokenizer reserves zero for padding and one for unknown words. A real subword tokenizer must match the model vocabulary and special-token convention. Adding positions at padded locations can reintroduce nonzero values, so retain the mask.

The same word appears twice. Which rows are equal before positions are added? What should the padded row look like afterward?

Rows 0 and 2 both look up token 2, so their word embeddings match. The two position vectors differ. Masking after addition zeros all eight components of the last row, including its position signal.

Reverse the input. Compare the word vectors for the two occurrences of blue before and after adding positions.

Both word lookups are identical. Positions zero and two add distinct vectors. Reversing this palindrome leaves the sequence unchanged, so also try blue sky.

Why pass padding_idx to the token embedding?|Suppress updates to the padding row|Mask every attention layer automatically|Sort tokens by length

The embedding controls one lookup table. Later operations still need a padding policy.

Vaswani et al. · Attention Is All You Need|https://arxiv.org/abs/1706.03762
"""

import torch
from torch import nn

torch.manual_seed(3)
vocab = {"blue": 2, "sky": 3}
ids = torch.tensor([vocab.get(t, 1) for t in "blue sky blue".split()] + [0])
word = nn.Embedding(4, 8, padding_idx=0)
position = nn.Embedding(4, 8)
x = word(ids) + position(torch.arange(len(ids)))
x = x.masked_fill(ids.eq(0)[:, None], 0)
print(ids, x)
assert x[-1].abs().sum() == 0
