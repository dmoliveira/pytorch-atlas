# How can a decoder consult the source again?

A single final encoder state has to summarize an entire sentence for every output step. When a decoder generates a number or a name, it may benefit from looking back at the source positions where that information appeared. An alignment mechanism computes a fresh weighted combination of source states for each decoder query.

In additive attention, project a decoder state and each source state into a common space. Add the projected vectors, apply tanh and take a learned scalar projection. The result is one compatibility score per decoder-source pair. A softmax across source positions gives an alignment distribution. The context vector is the weighted sum of the original source states.

The projections permit different encoder and decoder widths. The nonlinear activation matters. Without it, a linear score of the sum would split into a decoder-only scalar plus a source-only scalar. The decoder term would be identical across all source positions in that row. Softmax would cancel it and every query would use the same alignment.

## Compute a context from two real tokens and one pad

A decoder query sees source states A = `[2, 0]`, B = `[0, 4]` and a padding state `[90, 90]`. Suppose the learned score function produces the following values. The padding value is deliberately extreme so mistakes are easy to spot.

| Source | Raw score | Allowed | Weight after mask | Weighted state |
| --- | --- | --- | --- | --- |
| A | 0 | Yes | 0.25 | 0.5, 0 |
| B | log 3 | Yes | 0.75 | 0, 3 |
| Padding | 10 | No | 0 | 0, 0 |

The allowed exponential weights are one and three. Their sum is four, so the context is `[0.5, 3]`. Masking only the source vectors after computing unmasked weights would erase the large padding value but leave almost all probability assigned to it. Real tokens would receive tiny contributions. Exclude invalid scores before normalization.

### Quick check

Keep the same source states and mask. A different query gives equal scores to A and B. What is the second coordinate of its context vector?

> Equal allowed scores divide the probability evenly between the two real states.

**2**. The first state contributes zero to the second coordinate. The second contributes half of four. The padded position contributes nothing.

## Trace the broadcast across decoder time

The lab has two examples with four possible source positions of width five. Each decoder emits three queries of width seven. The two linear projections map to width eight. Adding singleton axes gives shapes `[2, 3, 1, 8]` and `[2, 1, 4, 8]`. Broadcasting creates a comparison vector for every query and source pair.

The scalar energy projection and `squeeze(-1)` leave `[2, 3, 4]` scores. The validity mask is derived from source lengths, then broadcast over decoder time. In the shorter example only the first two positions participate. Multiplying the resulting probabilities by the source tensor returns `[2, 3, 5]` contexts. The context width is the source width because the weighted values come from the original source.

Changing every padded source state to 10,000 leaves the contexts unchanged. This is a stronger test than inspecting one printed alignment. It directly challenges the promised irrelevance of the padding.

## Remove the nonlinearity and lose query dependence

Use two scalar queries and three scalar keys. Compare a purely additive score with the same operation followed by tanh. Predict which alignment rows should be identical.

```python
import torch

query = torch.tensor([[-2.], [2.]])
key = torch.tensor([[-1., 0., 1.]])
joint = query + key
plain = joint.softmax(-1)
curved = joint.tanh().softmax(-1)
print(plain.tolist(), curved.tolist())
torch.testing.assert_close(plain[0], plain[1])
assert not torch.allclose(curved[0], curved[1])
torch.testing.assert_close(curved.sum(1), torch.ones(2))
```

In the first table the query contributes only a common shift. In the second, tanh compresses different parts of the key range depending on the query. The resulting probabilities differ even though the largest key stays the largest in this scalar example. A richer projected space can change the ordering as well.

## Design a test for source-order handling

You permute the already encoded source states and their validity mask together while keeping the decoder query fixed. The context remains unchanged. Does this prove the whole translation model ignores source word order? Explain the result and design a second test.

> Separate the weighted-sum operation from the encoder that produced the states. Write the context as a sum indexed by source position.

### Worked solution

Permuting the states and mask together simply reorders the terms of the same weighted sum when scoring is shared across positions. Each state carries its own score through the permutation. An order-aware encoder may already have stored word position and surrounding context inside each vector. Permute the original input tokens before running the encoder again, then compare the new contexts and decoded outputs. Include examples whose meaning changes with word order. Invariance of one aggregation stage tells you little about information already encoded upstream.
