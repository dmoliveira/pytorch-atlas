"""Watch a signal cross twenty layers

A deep network can destroy information before training starts. For independent zero-mean weights, each preactivation adds fan-in contributions. Symmetric preactivations passed through ReLU lose about half their second moment. Set weight variance to two divided by fan-in to compensate in expectation.

Reuse exactly the same random matrices at different scales. Measure mean squared activation after each layer. ReLU outputs have positive mean, so their second moment differs from their variance. This simplified experiment ignores biases, normalization, residual paths and the correlations introduced by learning. Even a well-scaled finite network will fluctuate.

If the second moment halves at every layer, what fraction remains after twenty layers?

The multiplier is (1/2)²⁰, about 9.54 × 10⁻⁷. The measured ratio can vary with finite-width random layers.

Replace ReLU with the identity. Which of the two initialization scales now keeps the expected second moment roughly constant?

Without the rectifier, the factor of one half disappears. Variance 1/fan-in is the neutral choice for these square linear layers. The larger variance then doubles the second moment in expectation.

Why reuse the same matrices in both trials?|To isolate the effect of scaling|To eliminate finite-width variation entirely|To train the second model from the first

Matched random draws let us compare scales on the same directions. Try several seeds to study variability across directions.

He et al. · Delving Deep into Rectifiers (2015)|https://arxiv.org/abs/1502.01852
"""

import torch

torch.manual_seed(18)
torch.set_num_threads(1)
width = 128
inputs = torch.randn(256, width)
weights = torch.randn(20, width, width) / width**0.5
final = []
for gain in (1.0, 2**0.5):
    x = inputs
    for depth, w in enumerate(weights, 1):
        x = (x @ (gain * w)).relu()
        if depth in (1, 5, 10, 20):
            print(
                f"gain {gain:.2f}   depth {depth:2d}   moment {x.square().mean():.3g}"
            )
    final.append(x.square().mean())
torch.testing.assert_close(final[1] / final[0], torch.tensor(2.0**20))
