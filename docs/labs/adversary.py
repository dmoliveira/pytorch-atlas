"""Alternate two optimizers in a tiny GAN

Real observations follow a Gaussian centered at two. Give the generator a single trainable shift applied to unit Gaussian noise. Its opponent is a one-dimensional logistic discriminator. This restricted game lets us inspect the learned shift directly and removes complications of image generation.

For the discriminator step detach fake data from the generator graph. For the generator step freeze discriminator parameters but keep the path through its input differentiable. Each optimizer owns different parameters. Log several checkpoints because simultaneous learning can oscillate even when an ideal equilibrium exists.

If both distributions have the same unit variance, which shift would make them identical?

A shift of two turns a standard normal draw into a normal draw centered at two with the same unit variance.

Double the standard deviation of the real samples without changing the generator. Can agreement of the two means certify success?

A translation preserves variance, so the generator family cannot match the new spread. A linear discriminator also has limited ability to distinguish symmetric scale changes. Compare standard deviations and distributions alongside the two losses.

Why does wrapping the generator step in no_grad break training?|It also cuts the path from the discriminator output to the shift|It switches labels automatically|It samples more noise

Disabling gradients for the discriminator’s parameters preserves its input derivative. Disabling graph recording for the whole forward pass removes that derivative.

Goodfellow et al. · Generative Adversarial Nets (2014)|https://arxiv.org/abs/1406.2661
"""

import torch
from torch import nn
from torch.nn.functional import softplus

torch.manual_seed(8)
torch.set_num_threads(1)
shift = nn.Parameter(torch.tensor(0.0))
judge = nn.Linear(1, 1)
g_opt = torch.optim.Adam([shift], lr=0.02, betas=(0.5, 0.99))
d_opt = torch.optim.Adam(judge.parameters(), lr=0.03, betas=(0.5, 0.99))
for step in range(501):
    real = 2 + torch.randn(128, 1)
    fake = shift + torch.randn(128, 1)
    judge.requires_grad_(True)
    d_loss = (softplus(-judge(real)) + softplus(judge(fake.detach()))).mean()
    d_opt.zero_grad()
    d_loss.backward()
    d_opt.step()

    judge.requires_grad_(False)
    g_loss = softplus(-judge(fake)).mean()
    g_opt.zero_grad()
    g_loss.backward()
    g_opt.step()
    if step in (0, 100, 250, 500):
        print(
            f"{step}   shift {shift.item():.3f}   D loss {d_loss.item():.3f}   G loss {g_loss.item():.3f}"
        )
assert torch.isfinite(shift) and shift.grad is not None
