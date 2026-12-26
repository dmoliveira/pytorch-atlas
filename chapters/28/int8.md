# How can one large weight silence a different output channel?

A floating-point weight matrix can contain both large and very small values. A simple eight-bit representation stores an integer code for each weight and a floating-point scale for a group of codes. Multiplying a code by the scale reconstructs an approximation. The spacing between adjacent reconstructed values is the scale itself.

In symmetric quantization choose codes from −127 through +127. For a nonzero group, set `s = max(abs(w)) / 127`. Compute `q = round(w / s)` and clamp to the allowed range. With no clipping and exact arithmetic the reconstruction error cannot exceed half a step. That absolute guarantee can still permit a relative error of 100 percent for a sufficiently small value.

Which weights share the step size is a design decision. A single scale per matrix costs little metadata. One scale per output row allows a quiet channel to use the whole integer range even when a different row contains a much larger value. The cost is one scale for every row and a requirement that the inference path support that layout.

## Quantize a two-channel projection

The first row of a matrix is `[127, −63]` and the second is `[0.254, −0.126]`. The global maximum produces a step of one. The small row has its own maximum of 0.254, giving a local step of 0.002. Evaluate both representations on the input `[1, 1]`.

| Channel | Scale rule | Codes | Reconstructed output |
| --- | --- | --- | --- |
| Large | Global or local | [127, −63] | 64 |
| Small | Global | [0, 0] | 0 |
| Small | Local | [127, −63] | 0.128 |

The original small output is 0.128. Both global rounding errors are well below half a step, yet the entire second channel disappears. The locally scaled codes recover the output exactly in real arithmetic. These numbers were chosen to sit on the grid. Real weights usually leave some residual error.

### Quick check

A row has maximum absolute weight 2.54. With symmetric codes limited to 127 and no clipping, what is the maximum absolute rounding error for a single weight?

> Find the scale from the maximum and take half of that step.

**0.01**. The scale is 0.02. A value exactly halfway between two grid points lies 0.01 from either.

## Account for every byte in the lab

The lab exaggerates a common range imbalance by magnifying the first row and shrinking the second. A third row is set to zero. The expression `torch.where(limit > 0, limit / 127, ...)` assigns a harmless scale of one to an all-zero group, avoiding an undefined division. Keeping a singleton column on the row maxima aligns their scales with the input weights.

The 256 signed codes occupy 256 bytes. A single float32 scale adds four bytes, while eight independent scales add 32. The original float32 matrix needs 1,024 bytes. The recorded small row goes from zero nonzero codes to all 32 retained and its output mean squared error falls from about 0.00305 to `1.18e−7`.

The program restores floating-point weights before multiplying. It measures representation size and approximation quality. Measuring inference speed requires a runtime that executes the intended quantized operation on the target hardware.

## Show that the inputs control the output error

Two rounded weights can have small errors that add together or cancel. Hold the quantized matrix fixed and change the direction of the input. Compare the observed error to a worst-case bound from the input’s absolute sum.

```python
import torch

w = torch.tensor([127., 0.49, 0.49])
scale = w.abs().max() / 127
restored = (w / scale).round() * scale
x = torch.tensor([[0., 1., -1.], [0., 1., 1.], [0., 10., 10.]])
error = (x @ (w - restored)).abs()
bound = x.abs().sum(1) * scale / 2
print(error, bound)
assert (error <= bound).all()
torch.testing.assert_close(error, torch.tensor([0., 0.98, 9.8]))
```

The triangle inequality bounds the output error by half the scale times the sum of absolute input coordinates. The first row cancels the two errors. The final row nearly reaches the bound. Representative activations matter when comparing quantizers on task outputs.

## Decide whether finer scales always save space

A projection has 64 output rows and just two input columns. Compare float16 storage with eight-bit codes plus one float32 scale per row. At what integer input width would the latter first use fewer bytes, ignoring padding?

> Compare bytes per row for a general input width `d`. The scale costs four bytes regardless of width.

### Worked solution

The float16 matrix needs `64 × 2 × 2 = 256` bytes. Row-wise coding needs `64 × (2 + 4) = 384` bytes. The condition `d + 4 < 2d` first holds at five columns. Packing overhead, alignment and extra metadata can push the practical break-even point higher. Check the actual deployed format before reporting a compression ratio.
