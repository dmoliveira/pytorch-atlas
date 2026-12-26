"""Compress and reconstruct

An autoencoder learns to reconstruct an input through a bottleneck. A denoising variant sees corrupted measurements and is scored against clean targets. Useful structure is easier to retain than independent noise when the clean signal has low dimension.

Generate eight sensor readings from two latent variables. Train a linear encoder and decoder on paired data. Compare reconstruction error with raw noise on held-out rows. This controlled setting gives a strong low-rank assumption that may fail on real signals.

How many independent directions can the clean eight-dimensional signal occupy? Why might two bottleneck coordinates be enough?

Each clean row is a linear combination of the two rows of a 2 × 8 matrix. The clean data therefore has rank at most two. A two-unit bottleneck can represent that subspace. Noise within the same subspace may remain.

Try bottleneck widths one, two and eight. Compare MSE across seeds and explain why width one can underfit.

A rank-one product cannot represent two independent directions. Two units can span the clean subspace. Extra width permits fitting noise and needs validation.

What should serve as the target in this paired denoising task?|The clean signal|The injected noise alone|A random row

The network is optimized to return clean readings from corrupted observations.

Vincent et al. · Stacked denoising autoencoders|https://www.jmlr.org/papers/v11/vincent10a.html
"""

import torch
from torch import nn

torch.manual_seed(7)
clean = torch.randn(320, 2) @ torch.randn(2, 8)
noisy = clean + 0.3 * torch.randn_like(clean)
net = nn.Sequential(nn.Linear(8, 2), nn.Linear(2, 8))
opt = torch.optim.Adam(net.parameters(), lr=0.04)
for _ in range(250):
    loss = (net(noisy[:256]) - clean[:256]).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
for pred in (noisy[256:], net(noisy[256:])):
    print("validation MSE", (pred - clean[256:]).square().mean().item())
