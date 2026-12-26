"""Cache keys and values without changing the answer

A causal decoder produces one new query at a time. Old keys and values depend only on positions already processed. Store them and score each new query against the entire prefix. Compare this incremental path with one full triangular attention operation on the same inputs.

The new query has length one and the cached keys have length t. All t keys are legal here because no future positions have entered the cache. Do not blindly reuse a square causal mask for this rectangular case. This educational implementation concatenates tensors, which copies data. Production caches can preallocate memory instead.

For batch one, two heads, six positions, head width four and float32, how many bytes do the keys and values together occupy?

Two tensors × one batch × two heads × six positions × four features × four bytes = 384 bytes for this layer.

Set is_causal=True in the one-query call and compare the outputs. Why can an upper-left-aligned triangular mask give the wrong result?

The only query is placed at row zero in a one-by-t mask, so an upper-left triangle permits only the first key. For a single new token with a complete prefix, every cached key is legal. For multiple new queries, build a position-aware offset mask.

What grows linearly with sequence length in this cache?|Stored key and value elements per layer|The head width|The number of model parameters

Each generated position contributes one more key and one more value per head. A cache trades memory for reuse.

Hugging Face Transformers · How caching works|https://huggingface.co/docs/transformers/en/cache_explanation
"""

import torch
from torch.nn import functional as F

torch.manual_seed(8)
q, k, v = torch.randn(3, 1, 2, 6, 4)
full = F.scaled_dot_product_attention(q, k, v, is_causal=True)
keys, values = k[:, :, :0], v[:, :, :0]
out = []
for t in range(q.size(2)):
    keys = torch.cat([keys, k[:, :, t : t + 1]], dim=2)
    values = torch.cat([values, v[:, :, t : t + 1]], dim=2)
    latest = F.scaled_dot_product_attention(
        q[:, :, t : t + 1], keys, values, is_causal=False
    )
    out.append(latest)
cached = torch.cat(out, dim=2)
torch.testing.assert_close(cached, full)
print("cache bytes", sum(t.numel() * t.element_size() for t in (keys, values)))
print("max error", f"{(cached - full).abs().max():.2g}")
