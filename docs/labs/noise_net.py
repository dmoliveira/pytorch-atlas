"""Train a time-conditioned noise predictor

Scatter four tiny clusters around the corners of a square. For every training example select a fresh noise level, corrupt the two coordinates and train a network to predict the exact Gaussian noise used. The input includes the noise level because the same noisy coordinate has different meanings at different times.

Hold out a fixed collection of noise draws and clean points. Compare mean squared error with a zero predictor and inspect low-noise and high-noise regions separately. Predicting the added noise can be easiest where the clean object is hardest to see. A single denoising score is insufficient to establish sample quality.

Near pure noise, should a good predictor return something closer to the noisy input or to zero?

The noisy input. Near the high-noise end the observation is almost entirely the sampled disturbance, scaled by a factor close to one.

Remove the time feature from both the model and inputs. Compare errors within each noise range over several seeds. Why might the impact differ by range?

At a given noisy position a low-noise point may be close to its original corner, while a high-noise point may be almost pure noise. A model without the level averages incompatible targets when these regions overlap. Keep the evaluation draws fixed.

What is the training target for this model?|The sampled Gaussian perturbation before scaling|The class index of a corner|The current timestep

The squared loss trains a conditional mean noise estimate. The timestep helps the model interpret the observed coordinates.

Ho, Jain & Abbeel · Denoising Diffusion Probabilistic Models (2020)|https://arxiv.org/abs/2006.11239
"""

import torch
from torch import nn

torch.manual_seed(12)
torch.set_num_threads(1)


def draw(n):
    clean = 2 * torch.randint(2, (n, 2)).float() - 1 + 0.05 * torch.randn(n, 2)
    t = torch.rand(n, 1) * 0.98 + 0.01
    eps = torch.randn_like(clean)
    noisy = (1 - t).sqrt() * clean + t.sqrt() * eps
    return torch.cat([noisy, t], dim=1), eps


test, truth = draw(4096)
model = nn.Sequential(
    nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2)
)
opt = torch.optim.Adam(model.parameters(), lr=0.005)
for _ in range(600):
    x, target = draw(128)
    loss = (model(x) - target).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
with torch.no_grad():
    error = (model(test) - truth).square().mean(1)
    low, high = test[:, 2] < 0.2, test[:, 2] > 0.8
    print(f"zero {truth.square().mean():.3f}   model {error.mean():.3f}")
    print(f"low noise {error[low].mean():.3f}   high noise {error[high].mean():.3f}")
    assert error.mean() < truth.square().mean()
