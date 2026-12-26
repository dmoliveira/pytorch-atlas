# How small a change can a number store?

A training run uses less memory after switching part of the computation to a lower-precision format. The loss remains finite and most predictions barely change. Then two nearly tied classes swap places. To understand why, separate the range of magnitudes a format can represent from the spacing between neighboring values.

A floating-point format uses a sign, an exponent controlling scale and significant bits describing the value within that scale. Float16 uses five exponent bits and ten stored fraction bits. Bfloat16 uses eight exponent bits and seven stored fraction bits. Bfloat16 covers a broad range of magnitudes, while float16 has finer spacing around one. Neither preserves every float32 distinction.

Mixed precision allows selected operations to use a lower-precision dtype while keeping other work at higher precision. PyTorch autocast chooses eligible operations according to the device and its rules. Inspect the actual output dtype. A comparison between formats should include numerical error, end-task behavior and resource use for the same workload.

## Work out the spacing near one

Between 1 and 2, a normalized binary value has a leading one and a fixed number of fraction positions. With `p` stored fraction bits, the step there is `2⁻ᵖ`. Compare the distance from one to its next larger representable neighbor.

| Format | Fraction bits | Step above 1 | Next value, approximately |
| --- | --- | --- | --- |
| Float32 | 23 | 1 / 8388608 | 1.000000119 |
| Float16 | 10 | 1 / 1024 | 1.000976563 |
| Bfloat16 | 7 | 1 / 128 | 1.0078125 |

A value of 1.002 is nearer to 1 than to 1.0078125, so rounding to the nearest bfloat16 value removes the difference. Float16 retains a nearby value about 1.00195. As the exponent increases, spacing grows too. Around 1,024 the step immediately above that power of two is 1 in float16 and 8 in bfloat16.

### Quick check

For bfloat16 values between 2 and 4, by what factor does the spacing grow compared with the interval from 1 to 2?

> The number of fraction choices stays fixed while the scale doubles.

**2**. The step becomes 2 divided by 128, or 0.015625. Relative spacing stays comparable across normal exponent ranges.

## Explain what the matrix test measures

The baseline constructs a 64-by-64 input and compares `x @ x.T` inside and outside autocast. This product contains all row dot products, including squared row norms on the diagonal. A diagonal entry can be much larger than an off-diagonal entry. One absolute-error threshold may therefore have a different meaning across the matrix.

The CUDA branch requests float16 and the CPU branch requests bfloat16. Casting the result back to float32 makes subtraction convenient but cannot recover lost bits. The recorded CPU example reports a maximum absolute error around 0.28 and a mean around 0.019 across 4,096 outputs. The finiteness assertion detects infinities and NaNs. It would accept a finite result with a large error, so add an application-level check.

If every input is multiplied by 100, each exact dot product grows by 10,000. Absolute error can rise dramatically even when relative accuracy stays similar. For relative errors, stabilize the denominator near zero or report an absolute threshold for those entries.

## Collapse two distinct logits into one tie

Build a high-confidence numerical comparison between formats with two values near one. Use a CPU round trip so a particular accelerator is unnecessary. Predict the winner before and after conversion.

```python
import torch

logits = torch.tensor([[1., 1.002]])
half = logits.to(torch.float16).float()
brain = logits.to(torch.bfloat16).float()
print(half.tolist(), brain.tolist())
assert logits.argmax(1).item() == half.argmax(1).item() == 1
assert brain[0, 0] == brain[0, 1]
assert brain.argmax(1).item() == 0
assert (brain - logits).abs().max() < .003
```

The second score wins in float32 and float16. Both become one in bfloat16. The first maximum wins the tie. The error is below 0.003, yet the class changes. Count decision flips near the operating threshold or top-ranked boundary separately from the mean numerical error.

## Guarantee a stable winner

Suppose every approximate logit differs from its reference by at most 0.02. The two largest reference scores are 3.10 and 3.07. Can you guarantee the winning class remains unchanged? Derive a sufficient margin and identify the borderline case.

> Give the winner the most damaging negative error and its closest competitor the most favorable positive error.

### Worked solution

The winner can drop to 3.08 and the runner-up can rise to 3.09, so the order can reverse. A gap strictly greater than twice the error bound, here 0.04, guarantees a unique unchanged winner. Equality permits a tie. This reasoning assumes a bound for every score, stronger than a small average or a maximum observed on a limited sample. Validate realistic input ranges before relying on it.
