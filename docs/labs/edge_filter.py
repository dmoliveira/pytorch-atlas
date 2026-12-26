"""Find edges with a kernel

A small filter slides across an image and emits a weighted sum at every location. PyTorch Conv2d uses cross-correlation, so the kernel appears in the same orientation as written. A filter with opposite signs on the left and right responds to a vertical edge.

A five-pixel input with a three-pixel filter, unit stride and no padding yields three locations per axis. Inspect the output for a synthetic step before trying a complicated photograph. Constant patches cancel because the weights sum to zero.

The step starts at zero-based column 2. What are the three responses in the first output row?

The three patches see column patterns [0, 0, 1], [0, 1, 1] and [1, 1, 1]. Right minus left gives 1, 1 and 0 per row. The kernel spans three identical rows, giving [3, 3, 0].

Transpose the kernel and run it again. Then rotate the image by a quarter turn and repeat.

The transposed kernel compares rows and gives zeros on a vertical step. Rotating the image creates a horizontal edge and restores a response, with sign determined by orientation.

What spatial size results from padding by one at stride one here?|5 × 5|3 × 3|7 × 7

Each border adds one pixel, leaving 7 − 3 + 1 windows.

PyTorch · 2D convolution and cross-correlation|https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
"""

import torch
from torch.nn.functional import conv2d

x = torch.zeros(1, 1, 5, 5)
x[:, :, :, 2:] = 1
k = torch.tensor([[-1.0, 0.0, 1.0]]).repeat(3, 1)[None, None]
edges = conv2d(x, k)
print(edges[0, 0])
assert edges.shape == (1, 1, 3, 3) and edges.max() == 3
