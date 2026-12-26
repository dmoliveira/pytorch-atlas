# Why did cropping one frame change another variable?

A camera service keeps the latest frame in memory. A second routine crops out a license-free test pattern, paints the crop black and saves the original frame for comparison. The black patch appears in both. The two Python variables describe different rectangles, yet both point into the same storage.

Start with storage as a long numbered row of elements. The tensor adds a shape, a starting position called the storage offset and a stride for each axis. A stride answers a physical question. If I increase this index by one and leave all others fixed, how many elements do I move in storage? Measure the jump in elements. Multiply by `element_size()` to convert it to bytes.

For a matrix called `a`, the element at `a[i, j]` lives at position `offset + i × stride(0) + j × stride(1)`. Two names can describe the same element through different index calculations. A view changes the instructions for locating data while sharing the underlying storage. This saves memory and makes some transformations almost free. It also gives writes through either name an audience.

## Address a small crop by hand

Lay out the integers 0 through 11 as three rows of four. Moving down skips four elements and moving right skips one. Cut out the lower-right rectangle with `crop = a[1:, 1:3]`. Its first element occupies position 5 and its strides are still 4 and 1.

| Crop index | Address calculation | Parent index | Value |
| --- | --- | --- | --- |
| (0, 0) | 5 + 0 + 0 | (1, 1) | 5 |
| (0, 1) | 5 + 0 + 1 | (1, 2) | 6 |
| (1, 0) | 5 + 4 + 0 | (2, 1) | 9 |
| (1, 1) | 5 + 4 + 1 | (2, 2) | 10 |

The jump from 6 to 9 skips two elements outside the crop. Flattening this rectangle in row order requires jumps of 1, 3 and 1. A vector has just one stride, so `crop.view(-1)` cannot express that ordering. `reshape(-1)` can allocate a new contiguous buffer when necessary. Use `clone()` when an independent snapshot is part of the requirement.

### Quick check

Keep the same two rows, but select columns 0 and 2 with `a[1:, ::2]`. What storage position does the new crop use for index (1, 1)?

> Its offset is 4. Each column step now skips two elements.

**10**. Start at 4, move down one row by 4, then right one column by 2. This also describes the original entry at (2, 2).

## Read the transpose as a change of coordinates

In the lab, `arange(8)` places the values in a single line. Reshaping to two rows of four gives `x` strides of `(4, 1)`. Transposing swaps the two sizes and their strides. Walking down `y` now moves one element at a time. Verify that coordinate `(1, 0)` in the new view and coordinate `(0, 1)` in the parent both compute address 1.

The call to `y.contiguous()` lays this transposed order out as four ordinary rows of length two. Its strides become `(2, 1)`. Watch the placement of the assignment relative to that call. Moving the assignment earlier would change the value captured in the new buffer. A snapshot can be correct and still describe the wrong instant.

## Catch a copy that never happened

Suppose a function calls `contiguous()` defensively before drawing on a tensor. Predict the effect on an already contiguous argument and a transposed argument. Use the same line of code in both cases.

```python
import torch

a = torch.arange(12).reshape(3, 4)
snapshot = a.clone()
plain = a.contiguous()
turned = a.T.contiguous()
plain[1, 2] = -5
print(a[1, 2].item(), turned[2, 1].item(), snapshot[1, 2].item())
assert a[1, 2].item() == -5
assert turned[2, 1].item() == snapshot[1, 2].item() == 6
```

The print gives −5, 6 and 6. The input already satisfied the first layout request, so `plain` shares its data. The transpose required new storage. A test suite using only transposed inputs could miss the bug for months. For an editing routine, clone the region to edit and keep the original read-only by convention.

## Budget a batch of overlapping windows

A trace contains 1,000 single-precision samples. You need every length-100 window, starting one sample later each time, with no padding. Compute the number of windows and the data bytes required if you materialize every window. Can you safely subtract each window’s own mean in place through a shared view?

> Count the possible starting indices. Track sample 50 in the first two windows.

### Worked solution

The final start is 900, giving 901 windows. A dense copy takes `901 × 100 × 4 = 360400` bytes, versus 4,000 bytes for the trace, excluding metadata. A view made with `trace.unfold(0, 100, 1)` uses strides of one along both axes. Sample 50 appears at positions 50 and 49 in the first two windows. In-place writes demand potentially different results at the same address. Compute centered windows out of place, in blocks if memory is tight, and leave the shared trace intact.
