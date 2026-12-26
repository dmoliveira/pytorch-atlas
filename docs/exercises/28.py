"""Exercise 28 · Size a grouped-query attention cache

Implement cache_bytes(layers, batch, length, query_heads, kv_heads, head_dim, dtype). Return the integer bytes for all keys and values kept across decoder layers. Each group of query heads shares one key head and one value head. Ignore allocation overhead, padding and quantization metadata. Allow zero sequence length. Raise ValueError for a negative length, nonpositive dimensions or a nonintegral grouping. Do not allocate the cache.

Hint — A cache stores keys and values for each past token. After checking divisibility, which head count should enter the memory product?
"""

import torch


class PendingExercise(Exception):
    pass


def cache_bytes(layers, batch, length, query_heads, kv_heads, head_dim, dtype):
    raise PendingExercise  # Replace this line with your implementation.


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
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(cache_bytes)
    except PendingExercise:
        print("Pending. Implement cache_bytes and run again.")
    else:
        print("Checks passed for cache_bytes. Add one test of your own.")
