# Where can padding enter a transformer block?

An encoder accepts a batch of issue descriptions. Each description should receive the same representation whether it is processed alone or beside a much longer message. Padding makes a rectangular batch possible. It also creates artificial positions that can enter attention, residual connections and the final pooling calculation through different routes.

An encoder layer alternates two kinds of processing. Multi-head self-attention mixes information across positions. A feed-forward network then transforms each position separately with the same learned weights. Residual connections add the input of each sublayer to its transformed output. The matching widths let information travel directly through the block even when one transformation is small.

Layer normalization rescales features within a token. In the default post-normalization arrangement, each residual addition is followed by normalization. A pre-normalization variant normalizes the input to each transformation. In either case, normalizing feature coordinates does not remove padded positions from a sequence-level average. You still need to choose which rows belong in that average.

## Track a valid token and a padded token separately

Consider three output vectors from a two-feature encoder. Two rows represent real words. The last row came from padding. A key padding mask prevents a query from taking information from that last key. The padded position can still act as a query, receive information from real keys and carry its own residual.

| Position | Output | Valid weight | Contribution to masked sum |
| --- | --- | --- | --- |
| 0 | 3, 1 | 1 | 3, 1 |
| 1 | 1, 5 | 1 | 1, 5 |
| 2 | 8, −3 | 0 | 0, 0 |

The valid sum is `[4, 6]` and the valid count is two. The masked mean is `[2, 3]`. Averaging all rows gives `[4, 1]`. Even forcing the last vector to zero before taking the ordinary three-row average would give `[4/3, 2]`. A correct mean must also use the correct denominator.

### Quick check

Append two more padding positions with arbitrary outputs. Keeping the same two real vectors and applying a correct masked mean, what is the second coordinate of the pooled result?

> Sum only the valid second coordinates. The denominator counts contributing tokens.

**3**. The two valid values are 1 and 5. Neither the additional states nor their count enters the mean.

## Inspect the two-head encoder’s contract

The program sets a model width of eight and two attention heads. Each head therefore compares four-coordinate projected vectors. After concatenation and output projection the width is eight again. The feed-forward sublayer expands to sixteen hidden coordinates, applies its activation and projects back to eight for the residual connection.

`batch_first=True` gives input shape `[1, 3, 8]`. The Boolean `src_key_padding_mask` has shape `[1, 3]` and marks the final key with true to exclude it. This convention differs from the allowed-position mask used in the preceding manual attention example. Name masks by their meaning and invert them explicitly at API boundaries.

The test adds 50 to the padded input and compares only the first two output rows. It checks the isolation of valid queries from a padded key. It places no requirement on the last output. The printed average slices out the two valid rows, an approach that works for this one fixed length.

## Add a padding-invariance test

Compare a sequence processed on its own with the same sequence followed by two large, irrelevant vectors. Use a mask in the encoder and a second application of that mask when forming the summary.

```python
import torch

torch.manual_seed(31)
layer = torch.nn.TransformerEncoderLayer(4, 2, 8, dropout=0., batch_first=True).eval()
real = torch.randn(1, 2, 4)
extra = 20 * torch.randn(1, 2, 4)
padded = torch.cat([real, extra], dim=1)
pad = torch.tensor([[False, False, True, True]])
expected = layer(real).mean(1)
states = layer(padded, src_key_padding_mask=pad)
summary = states.masked_fill(pad[..., None], 0).sum(1) / (~pad).sum(1, keepdim=True)
print((summary - expected).abs().max().item())
torch.testing.assert_close(summary, expected, atol=1e-5, rtol=1e-5)
assert not torch.allclose(states.mean(1), expected)
```

The masked and unpadded summaries agree to floating-point tolerance. The ordinary mean includes two extra states. A useful regression test repeats this experiment at several lengths with different padding values. Define a separate policy for entirely empty descriptions before attempting a division by the valid count.

## Audit a bidirectional encoder used for prediction

A colleague trains this encoder to predict the next token at every position in a complete sequence. They supply only a key padding mask. Explain how the model could see a target during training and design a test that detects the problem even when every sequence has equal length.

> Decide which future keys a real query may access. Perturb the suffix while keeping the prefix unchanged.

### Worked solution

A padding mask excludes artificial positions but permits later real words. With shifted targets, position `t + 1` can supply the very token position `t` must predict. Add a causal restriction along with the padding policy for autoregressive use. In evaluation mode compare two sequences with an identical prefix and different suffixes. The output logits anywhere in the shared prefix must agree within tolerance. A bidirectional encoder is appropriate when the full input is genuinely available, such as classifying a completed issue report.
