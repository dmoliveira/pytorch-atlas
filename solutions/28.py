"""Size a grouped-query attention cache

Implement cache_bytes(layers, batch, length, query_heads, kv_heads, head_dim, dtype). Return the integer bytes for all keys and values kept across decoder layers. Each group of query heads shares one key head and one value head. Ignore allocation overhead, padding and quantization metadata. Allow zero sequence length. Raise ValueError for a negative length, nonpositive dimensions or a nonintegral grouping. Do not allocate the cache.

A cache stores keys and values for each past token. After checking divisibility, which head count should enter the memory product?

For each token in each layer a sequence stores two arrays of shape [kv_heads, head_dim]. Multiplying by the element width gives bytes. Grouping 32 query heads into eight key-value heads divides storage by four at fixed head width. This estimate says nothing about the time spent reading the cache or computing attention.
"""

import torch


def cache_bytes(layers, batch, length, query_heads, kv_heads, head_dim, dtype):
    if (
        length < 0
        or min(layers, batch, query_heads, kv_heads, head_dim) <= 0
        or query_heads % kv_heads
    ):
        raise ValueError("Invalid dimensions or grouping")
    width = torch.empty(0, dtype=dtype).element_size()
    return 2 * layers * batch * length * kv_heads * head_dim * width


def check(fn):
    dense = fn(32, 1, 2048, 32, 32, 128, torch.float16)
    grouped = fn(32, 1, 2048, 32, 8, 128, torch.float16)
    assert dense == 2**30 and grouped == 2**28, (
        "Count both K and V with the stored head count."
    )
    assert fn(2, 3, 5, 8, 1, 16, torch.float32) == 3840
    assert fn(1, 2, 0, 8, 2, 4, torch.bfloat16) == 0
    assert fn(32, 8, 2**22, 64, 4, 64, torch.uint8) == 2**39
    for length, q, k in [(1, 8, 3), (1, 8, 0), (-1, 8, 1), (2, 0, 1)]:
        try:
            fn(1, 1, length, q, k, 4, torch.float16)
        except ValueError:
            continue
        raise AssertionError("Reject invalid lengths and head groups.")


if __name__ == "__main__":
    check(cache_bytes)
    print("Reference checks passed for cache_bytes.")
