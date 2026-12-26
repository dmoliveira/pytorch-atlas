"""Audit mixed precision

A smaller numerical format can reduce bandwidth and unlock specialized matrix units. Float16 has limited exponent range. Bfloat16 retains a wider range with fewer fraction bits. Kernel support and speed vary by device.

Autocast chooses operation-specific precision. Keep reference weights in float32 and compare the error against a float32 result. During CUDA float16 training a gradient scaler helps avoid underflow. This experiment is inference only, with CPU bfloat16 as the non-CUDA branch.

How many scalar errors are being compared? Must the largest absolute error be at least as large as the mean absolute error?

The 64 × 64 product contains 4,096 entries. Each absolute difference is nonnegative, so their mean cannot exceed the maximum. Casting the result to float32 for comparison does not restore precision lost earlier.

Compare the maximum and mean absolute error for inputs at scales 1 and 100. Count nonfinite outputs as well.

Scaling both inputs by 100 scales exact products by 10000. Absolute error may grow dramatically and float16 can overflow. Check torch.isfinite before accepting speed measurements.

Why keep a float32 reference?|Measure accuracy changes|Guarantee identical execution time|Eliminate memory traffic

A throughput improvement matters only if the output remains useful.

PyTorch · Automatic mixed precision|https://docs.pytorch.org/docs/stable/amp.html
"""

import torch

torch.manual_seed(11)
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.bfloat16
x = torch.randn(64, 64, device=device)
ref = x @ x.T
with torch.autocast(device_type=device, dtype=dtype):
    out = x @ x.T
err = (out.float() - ref).abs()
print(device, out.dtype, err.max().item(), err.mean().item())
assert torch.isfinite(out).all()
