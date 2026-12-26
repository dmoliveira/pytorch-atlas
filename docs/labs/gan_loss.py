"""Why change the generator’s objective?

A discriminator outputs a logit s and gives a generated sample probability D = sigmoid(s) of being real. A generator minimizing log(1 − D) wants a high score, yet the derivative with respect to s is −D. A confident discriminator that rejects fakes can leave the generator almost no learning signal.

The non-saturating alternative minimizes −log(D), whose derivative is D − 1. Use stable softplus expressions for both losses and inspect their derivatives on the same logits. This comparison measures the gradient entering the discriminator, before its own input Jacobian and the generator’s parameter derivatives.

At a fake logit of −10, which objective gives a derivative with magnitude close to one?

The non-saturating derivative D − 1 is about −0.99995, while the minimax derivative −D is about −0.000045.

Derive both derivatives at score zero. Does the larger gradient at negative scores guarantee useful generator updates?

At zero both derivatives are −0.5. If the discriminator is locally constant with respect to its input, its input Jacobian can still block both gradients. Changing the scalar objective addresses only one source of saturation.

Which loss gives a strong logit gradient for a confidently rejected fake?|Negative log of the predicted real probability|Log of one minus the real probability|A detached scalar score

The derivative of negative log sigmoid approaches −1 as the score becomes very negative.

Goodfellow et al. · Generative Adversarial Nets (2014)|https://arxiv.org/abs/1406.2661
"""

import torch
from torch.nn.functional import softplus

s = torch.tensor([-10.0, -3.0, 0.0, 3.0, 10.0], requires_grad=True)
minimax = -softplus(s)
non_saturating = softplus(-s)
(g1,) = torch.autograd.grad(minimax.sum(), s)
(g2,) = torch.autograd.grad(non_saturating.sum(), s)
for score, a, b in zip(s.tolist(), g1.tolist(), g2.tolist()):
    print(f"logit {score:4.0f}   minimax {a:.5f}   non-saturating {b:.5f}")
torch.testing.assert_close(g1, -s.sigmoid())
torch.testing.assert_close(g2, s.sigmoid() - 1)
