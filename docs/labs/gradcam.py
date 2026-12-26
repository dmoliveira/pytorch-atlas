"""Locate the evidence for a vertical bar

A tiny image classifier recognizes vertical and horizontal stripes. Which spatial regions support its vertical score? Train on stripes at several positions. Keep the final convolutional activations and differentiate the vertical logit with respect to every channel and location.

Grad-CAM averages those gradients spatially to get a weight for each channel, then applies ReLU to the weighted sum of feature maps. In this global-average-pooling classifier the weights have an exact formula, so we can verify them. A heat map is a diagnostic. Demonstrating causal dependence needs an intervention such as masking a region and rerunning the model.

For 8 by 8 maps and a linear head after global averaging, what constant divides each classifier weight in the gradient?

Divide the head weight by 64. The spatial mean assigns 1/64 of each feature map’s averaged value to the derivative at each location.

Remove the three columns with the largest average activation heat and recompute the vertical score. Which control would help interpret the change?

Compare with masking three low-heat columns and random sets of the same size on many inputs. Masking creates unusual images, so a logit drop is evidence for sensitivity to that edit and may also reflect distribution shift.

Why differentiate a logit instead of a hard predicted label?|Argmax has no useful local gradient for this purpose|Logits contain the original pixels|Gradients require normalized labels

A differentiable class score carries local sensitivity back to the convolutional maps. A discrete class index stays constant over most small perturbations.

Selvaraju et al. · Grad-CAM (2017)|https://arxiv.org/abs/1610.02391
"""

import torch
from torch import nn

torch.manual_seed(7)
torch.set_num_threads(1)
x = torch.zeros(12, 1, 8, 8)
for i in range(6):
    x[i, 0, :, i + 1] = 1
    x[i + 6, 0, i + 1, :] = 1
y = torch.arange(12) // 6
features = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU())
head = nn.Linear(8, 2)
opt = torch.optim.Adam([*features.parameters(), *head.parameters()], lr=0.04)
for _ in range(100):
    logits = head(features(x).mean((2, 3)))
    loss = nn.functional.cross_entropy(logits, y)
    opt.zero_grad()
    loss.backward()
    opt.step()
maps = features(x[2:3])
vertical = head(maps.mean((2, 3)))[0, 0]
(gradient,) = torch.autograd.grad(vertical, maps)
weights = gradient.mean((2, 3), keepdim=True)
torch.testing.assert_close(weights.flatten(), head.weight[0] / 64)
heat = (weights * maps).sum(1).relu()[0].detach()
print("training hits", (logits.argmax(1) == y).sum().item(), "/ 12")
print("heat over columns", (heat.mean(0) * 1000).round().int().tolist())
assert heat.max() > 0
