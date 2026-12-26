"""Views, strides and memory

A camera streams eight samples in a row. Reshape them into two channels of four samples. The underlying storage can stay flat. A stride tells PyTorch how many storage elements to skip when an index advances by one.

Transposing swaps the indexing rules. A write through a shared view affects the source. A contiguous copy of this transpose rearranges the bytes. Calling contiguous on an already contiguous input may return that input, so use clone when independence is essential.

When you assign 99 to the transposed view at [1, 0], which element of the original changes? Will the contiguous copy follow?

The transposed strides are (1, 4), so index [1, 0] refers to storage offset 1. That is x[0, 1]. Here the transpose is noncontiguous and contiguous() made a separate copy before the write. Its value stays 1.

Predict both stride pairs. Change y[1, 0] to 99 after creating z. Which earlier tensors change?

x has strides (4, 1) and y has (1, 4). The write reaches x[0, 1]. The copy z keeps its old value.

Which operation guarantees independent storage here?|clone()|transpose(0, 1)|view(-1) on x

A clone allocates its own storage. Shape alone cannot tell you whether two tensors share memory.

PyTorch · Tensor views and contiguity|https://docs.pytorch.org/docs/stable/tensor_view.html
"""

import torch

x = torch.arange(8).reshape(2, 4)
y = x.T
z = y.contiguous()
print(x.stride(), y.stride(), z.stride())
y[1, 0] = 99
print(x, z)
assert x[0, 1] == 99 and z[1, 0] == 1
