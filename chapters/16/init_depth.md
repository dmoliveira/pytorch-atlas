# Why can a signal fade before training begins?

Stack twenty linear transformations with ReLU activations. Even before any training, the scale of the initial weights decides whether useful variation survives to the output. A small mismatch repeated at every layer can become enormous. To reason about this propagation, track the second moment, the average of squared activations.

The second moment differs from variance when a distribution has a nonzero mean. ReLU turns negative inputs into zero and leaves positive inputs untouched. A symmetric preactivation distribution therefore loses half its squared mass on average and acquires a positive mean. Directly measuring the mean square makes the propagation calculation simpler.

For a linear unit with `n` inputs, independent zero-mean weights of variance `s²` and input second moment `q`, the expected preactivation square is `n s² q` under the usual independence assumptions and zero bias. Cross terms average away. Under symmetry, ReLU then leaves approximately `n s² q / 2`. Choosing `s² = 2 / n` balances that factor in expectation. This is the motivation for the rectifier-aware scaling developed by He and colleagues.

## Predict a four-layer signal budget

Suppose the input second moment is one, every layer has the same width and the idealized symmetry calculation applies at each layer. Compare two choices of weight variance, `1 / n` and `2 / n`.

| ReLU layers | Variance 1/n | Variance 2/n |
| --- | --- | --- |
| 0 | 1 | 1 |
| 1 | 0.5 | 1 |
| 2 | 0.25 | 1 |
| 4 | 0.0625 | 1 |
| 10 | 0.0009765625 | 1 |

The first initialization loses a factor of sixteen after just four layers. The second aims to preserve the expected scale. A single network instance can deviate substantially from this ideal. Channels are finite, activations become correlated and the same weights are shared across a batch. Use the calculation to choose an initial experiment and measure the actual network.

### Quick check

For a ReLU layer with 128 inputs and zero bias, what weight standard deviation corresponds to a variance of `2 / 128`?

> Take the square root after computing the variance. Standard deviation is the scale applied to a unit normal draw.

**0.125**. The variance is one sixty-fourth, giving a standard deviation of one eighth.

## Separate two claims hidden in the printed ratio

The lab samples one stack of twenty weight matrices and reuses it for both gains. The matrices initially have the `1 / √width` scale. The second pass multiplies each by √2. Input values and directions of the random weights are identical across runs. The recorded final second moments are about `1.83 × 10⁻⁶` and 1.92.

Why does the final assertion expect a ratio of `2²⁰` even though the second run drifts away from one? ReLU is positively homogeneous. For positive `a`, `ReLU(ax) = a ReLU(x)`. Scaling every weight by √2 multiplies the final activations by `(√2)²⁰` along this same bias-free path. Squaring gives the stated ratio. This deterministic comparison and the expectation over random networks answer different questions.

## Break the scaling law with a bias

Use fixed small matrices to compare two depth-three networks that share all weights apart from a gain. Then give every layer the same additive bias and see which identity fails.

```python
import torch

w = torch.tensor([[1., -.1], [.2, .8]])
def forward(gain, bias):
    x = torch.tensor([[1., 2.]])
    for _ in range(3):
        x = (x @ (w * gain) + bias).relu()
    return x

plain = forward(1., 0.)
scaled = forward(2., 0.)
print(plain.tolist(), scaled.tolist(), forward(2., 1.).tolist())
torch.testing.assert_close(scaled, 8 * plain)
assert not torch.allclose(forward(2., 1.), 8 * forward(1., 1.))
```

Doubling every weight makes the bias-free output eight times larger. With a fixed added offset the last layer receives contributions with different numbers of gain factors. A single common multiplier can no longer be extracted. Residual paths also combine signals that have passed through different numbers of transformations.

## Generalize the calculation to a leaky rectifier

A leaky ReLU returns its input for positive values and one tenth of its input for negative values. Under the same symmetric preactivation assumptions, derive the fraction of the second moment retained and the variance needed to preserve scale.

> Square the negative-side slope before combining the two halves of the distribution.

### Worked solution

The positive half contributes 0.5 of the original second moment. The negative half contributes `0.5 × 0.1² = 0.005`. The retained fraction is 0.505. Solve `0.505 n s² = 1` to get `s² = 2 / (1.01n)`. Setting the negative slope to zero recovers the ordinary ReLU result, while a slope of one recovers the linear variance `1 / n`. These endpoint checks can catch a missing square in the derivation.
