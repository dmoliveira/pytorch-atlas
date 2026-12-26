"""Spend an integer scale on each channel

A weight matrix has one output row with much larger magnitude than its neighbors. A single symmetric scale must accommodate that extreme value. Small weights may all round to zero. Assigning a separate scale to each output channel can preserve more of their structure.

Use signed integers from −127 through 127 and store a floating-point scale for each group. Dequantize before multiplying to isolate rounding error. Count both codes and scales. This is a storage simulation. It cannot establish latency gains without a device-specific integer kernel and timing measurements.

If the largest magnitude is 127, which weights round to zero under a single tensor-wide scale?

A scale of one rounds magnitudes below 0.5 to zero. PyTorch rounds ties to even, so exactly ±0.5 also maps to zero.

Replace one row with all zeros. Why is a special case needed when computing that row’s scale?

Its maximum is zero, so naive division gives an invalid ratio. Choose any positive fallback scale such as one. An all-zero code then reconstructs that row exactly.

What is the storage cost of eight float32 row scales?|32 bytes|8 bytes|256 bytes

Every float32 scale occupies four bytes. Packed weights and scales both belong in the storage budget.

Jacob et al. · Quantization and Training of Neural Networks (2017)|https://arxiv.org/abs/1712.05877
"""

import torch

torch.manual_seed(11)
w = torch.randn(8, 32)
w[0] *= 100
w[1] *= 0.01
w[2] = 0
x = torch.randn(128, 32)
for per_row in (False, True):
    limit = w.abs().amax(1, keepdim=True) if per_row else w.abs().max()
    scale = torch.where(limit > 0, limit / 127, torch.ones_like(limit))
    codes = (w / scale).round().clamp(-127, 127).to(torch.int8)
    restored = codes.float() * scale
    error = (x @ restored.T - x @ w.T).square().mean(0)
    total = codes.numel() * codes.element_size() + scale.numel() * scale.element_size()
    print(
        "per row",
        per_row,
        "bytes",
        total,
        "small row nonzeros",
        codes[1].count_nonzero().item(),
    )
    print(f"small row MSE {error[1]:.3g}   mean MSE {error.mean():.3g}")
    assert (w - restored).abs().le(scale / 2 + 1e-5).all()
