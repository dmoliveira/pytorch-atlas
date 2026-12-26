"""Read a tensor like a table

Imagine two sensors sending three readings each. A tensor stores those six values and a shape. Choose a meaning for every axis before writing code. Here the first index picks a sensor, the second picks a time.

A reduction removes the axis it consumes. To compare sensors, average across time with dim=1. To compare moments, average across sensors with dim=0. Keeping a size-one axis makes it possible to subtract a different mean from each row.

What shape will the row means have with keepdim=True? Write the second sensor’s three centered readings.

Averaging across columns leaves one number per sensor. Keeping the axis gives shape [2, 1], so each mean can be subtracted across its own row. The second mean is (4 + 5 + 6) / 3 = 5. The centered readings are −1, 0 and 1.

Change the readings to [[2, 4, 6], [1, 3, 5]]. Find the mean at each time, then subtract it from both sensors.

Use x - x.mean(dim=0, keepdim=True). The means are 1.5, 3.5 and 5.5. Every column now sums to zero.

Which shape does x.mean(1) return for a 2 × 3 tensor?|[2]|[3]|[2, 1]

The time dimension disappears, leaving one number per sensor. To retain it, pass keepdim=True.

PyTorch · Tensor fundamentals|https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html
"""

import torch

x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(x.shape, x.dtype, x.device)
print("Second sensor", x[1])
print("Sensor means", x.mean(dim=1))
centered = x - x.mean(dim=1, keepdim=True)
print(centered)
assert torch.allclose(centered.mean(1), torch.zeros(2), atol=1e-6)
