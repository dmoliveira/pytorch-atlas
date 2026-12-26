# Which parts of yesterday’s attention can a decoder reuse?

A causal language model emits one token at a time. At a fixed layer, an earlier token cannot depend on future inputs. During deterministic inference its key and value vectors can therefore be stored and reused when a later query arrives. This collection is the key-value cache. Each decoder layer keeps its own entries.

For the newest query, compute its dot products with all eligible keys, scale the scores, normalize them and use the weights to combine the cached values. The query changes on every step, so its attention probabilities must be computed again. Earlier queries are unnecessary for this one new output.

Caching trades memory for computation. A single query still has to read a longer prefix as generation proceeds. Correctness depends on matching the original attention mask, positions and model weights, including any position-dependent transformations already applied to cached entries. A stale cache can silently give a plausible answer for the wrong prefix.

## Follow one query after three tokens

Use one head with width one. Let the latest query be one, keys be `[0, log 2, 0]` and values be `[2, 5, 8]`. The usual division by the square root of head width has no effect here. All three positions are legal for the last token.

| Position | Exponential of score | Probability | Contribution |
| --- | --- | --- | --- |
| 0 | 1 | 0.25 | 0.5 |
| 1 | 2 | 0.50 | 2.5 |
| 2 | 1 | 0.25 | 2 |

The last full-sequence row returns five. A one-query call with these three keys should do the same. A triangular mask aligned to the upper left of a one-by-three score matrix would show only the first entry and return two. The local row index of the new query differs from its absolute sequence position.

### Quick check

Append a fourth position with key zero and value ten. For a new query of one, what is the weighted output using all four positions?

> The old unnormalized numerator was 20 with denominator four. Add a sender with exponential weight one.

**6**. The new numerator is 30 and the denominator is five. Adding a new key changes the normalized weight of each older one.

## Compare full attention with the incremental calls

Unpacking the first tensor gives `q`, `k` and `v` with axes for batch, heads, sequence and head width. The reference call computes every query with causal masking. The loop starts with zero-length views, appends one key and value at a time and submits a query with sequence length one.

The cache contains exactly the legal prefix, including the current position. That makes `is_causal=False` appropriate for this one-query case with no padding. Concatenating the outputs along dimension two reconstructs all six positions. The recorded maximum difference is about `1.8e−7`, consistent with floating-point reordering.

The final cache has `2 × 1 × 2 × 6 × 4` float32 elements, occupying 384 bytes. Repeated `torch.cat` copies prior entries and is convenient for inspection. A preallocated buffer with a write index can avoid repeatedly moving the prefix in a serving loop.

## Decode two new queries in the same call

Suppose three tokens are already cached and two more arrive together. The first new query must be barred from seeing the second new key. Construct a Boolean mask from absolute positions and compare the result with two rows of full causal attention.

```python
import torch
from torch.nn.functional import scaled_dot_product_attention as attend

gen = torch.Generator().manual_seed(11)
q, k, v = torch.randn(3, 1, 1, 5, 4, generator=gen)
allowed = torch.arange(5)[None, :] <= torch.arange(3, 5)[:, None]
full = attend(q, k, v, is_causal=True)
chunk = attend(q[:, :, 3:], k, v, attn_mask=allowed)
print(allowed, (chunk - full[:, :, 3:]).abs().max())
torch.testing.assert_close(chunk, full[:, :, 3:])
assert allowed.sum(1).tolist() == [4, 5]
```

In this functional API a true Boolean mask entry permits attention. The two rows allow four and five keys respectively. A fully unmasked call would leak the fifth value to the earlier query. For a padded batch combine these position comparisons with a mask for valid keys in each sequence.

## Budget a cache for a multi-layer model

A decoder has 32 layers, eight key-value heads per layer, head width 128 and a 4,096-token context. Each element occupies two bytes. How much cache does one sequence use? What happens if four sequences use separate caches?

> Count both keys and values for every layer, using the number of key-value heads. Divide by `2²⁰` for MiB.

### Worked solution

One sequence costs `2 × 32 × 8 × 4096 × 128 × 2 = 536,870,912` bytes, or 512 MiB. Four independent sequences use 2 GiB. Query heads may outnumber key-value heads when several share a cache entry. Model weights, padding, allocation overhead and temporary workspaces add to this estimate. Benchmark prompt processing and subsequent token generation separately because they exercise different shapes and memory traffic.
