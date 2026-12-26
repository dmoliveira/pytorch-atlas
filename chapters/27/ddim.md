# How can a deterministic sampler produce different outputs?

A generator starts with a random scalar and moves toward one of two valid clean values, −1 and +1. Once the starting value is fixed, every later update is deterministic. A collection of random starts can still produce a distribution. This separation lets us compare different sampling schedules using exactly the same input draws.

Use the observation form `x = a x₀ + σ ε` with `σ = √(1 − a²)`. A reverse step estimates the clean component and the noise at the current amplitude `a`, then recombines them with a larger amplitude `b`. The deterministic DDIM rule used here keeps the same estimated noise direction within a step. It adds no extra randomness between calls.

The two-point model gives us an exact posterior mean for the denoiser. That removes neural network training error from the experiment. We can study how the number and spacing of steps affect generated values even with an ideal squared-error predictor at each noise level.

## Calculate a trajectory with two calls

Start at `x = 1` with signal amplitude 0.1. Estimate the clean value by `tanh(a x / (1 − a²))`. Infer the noise as `(x − a clean) / σ`. Move to amplitude 0.6, then finish at one. The table keeps four decimals for display.

| From a | To b | Current x | Clean estimate | Noise estimate | Next x |
| --- | --- | --- | --- | --- | --- |
| 0.1 | 0.6 | 1.0000 | 0.1007 | 0.9949 | 0.8563 |
| 0.6 | 1.0 | 0.8563 | 0.6656 | 0.5712 | 0.6656 |

The first step forms `0.6 × 0.1007 + 0.8 × 0.9949`, about 0.8563. At the next call the model interprets that value as stronger evidence for the positive mode because the assumed noise level is smaller. Jumping straight from 0.1 to one would return only 0.1007.

### Quick check

A step finishes at `b = 1`. Its clean estimate is −0.75 and its inferred noise is 1.6. What is the updated value?

> The coefficient multiplying the noise is `√(1 − b²)`.

**-0.75**. The final noise coefficient vanishes. This is why the last step returns exactly its own clean estimate.

## Read the schedule and the two evaluation metrics

The lab uses 4,096 standard normal starts. These approximate the marginal at signal amplitude 0.01, where the clean contribution is tiny. Each call to `sample` copies the original array. Pairing adjacent schedule entries produces the requested number of updates, and the last amplitude appears only as a destination. That prevents a division by zero when estimating noise.

The expression `abs(abs(generated) - 1)` measures distance to the nearer valid point. Its mean falls from roughly 0.9921 with one call to about 0.0001 with 64. The positive fraction remains close to 0.499 throughout. A one-step sampler can balance the two signs and still place almost every output near the middle.

Repeating the call with the same array and schedule checks determinism. It says little about whether the initial random distribution or the spacing of calls is appropriate for another dataset.

## Prove a symmetry of the reverse step

Use paired positive and negative starts and include one exactly zero input. Test whether the trajectory keeps the pairs symmetric. Predict where the zero input will finish.

```python
import numpy as np

x = np.array([-1., -0.5, 0., 0.5, 1.])
levels = [0.1, 0.6, 1.]
for a, b in zip(levels, levels[1:]):
    clean = np.tanh(a * x / (1 - a*a))
    eps = (x - a * clean) / np.sqrt(1 - a*a)
    x = b * clean + np.sqrt(1 - b*b) * eps
    print(x.round(4))
    np.testing.assert_allclose(x, -x[::-1], atol=1e-12)
assert x[2] == 0
np.testing.assert_allclose(x[-1], 0.6656081, atol=1e-6)
```

The hyperbolic tangent is odd. Subtraction and scaling preserve the paired signs at every step, leaving zero fixed. Zero is a possible deterministic trajectory even though it is absent from the target distribution. Exact zero has probability zero under a continuous normal start but can occur with rounded or manually chosen inputs.

## Compare two schedules on a deployment budget

Schedule A produces all outputs at +1. Schedule B yields equal numbers at −0.96 and +0.96. Both cost eight calls. Which wins on mean distance to a valid point? Which better approximates the balanced target under mean absolute transport cost?

> In one dimension, match sorted generated values with sorted reference values and average their absolute differences.

### Worked solution

A has distance zero and B has distance 0.04 to the nearest mode. For transport, half of A’s mass must move from +1 to −1, giving average cost one. Every point of B moves only 0.04 to its corresponding sign. This comparison rewards both location and coverage. For a larger experiment report cost against the number of denoiser calls and repeat the paired comparison on fresh starting draws.
