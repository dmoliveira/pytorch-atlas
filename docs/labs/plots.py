"""Visualize generalization

A training curve can improve while validation performance deteriorates. Plot both on the same axes using the same loss definition. Synthetic data with only twelve noisy observations lets you see a flexible model begin to fit accidental fluctuations.

Evaluate after each update and record Python numbers so the history does not retain computation graphs. Select a checkpoint by validation error. If that choice is repeated many times the validation result becomes optimistic, so keep an untouched test set.

What are the smallest and largest possible update numbers printed by the script? Why might the best one be earlier than the final update?

Loss is recorded after each of 300 updates. The list uses indices 0 through 299, so adding one yields update numbers 1 through 300. A network can start fitting fluctuations in the twelve noisy training points after it has captured most of the underlying curve.

Increase noise to 0.6 and repeat with several seeds. Save the best parameters instead of just their step.

When validation improves, save a deep copy of the state dictionary. Reload it before testing. An ordinary state_dict alone can keep references to changing tensors.

Why use item() for a scalar loss history?|Avoid retaining autograd graphs|Increase the batch size|Guarantee higher accuracy

A Python float is sufficient for plotting and carries no backward graph.

Matplotlib · Figures, axes and labels|https://matplotlib.org/stable/users/explain/quick_start.html
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

torch.manual_seed(5)
x = torch.linspace(-1, 1, 12)[:, None]
y = (4 * x).sin() + 0.3 * torch.randn_like(x)
v = torch.linspace(-1, 1, 101)[:, None]
net = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1))
opt = torch.optim.Adam(net.parameters(), lr=0.03)
training, valid = [], []
for _ in range(300):
    opt.zero_grad()
    (net(x) - y).square().mean().backward()
    opt.step()
    with torch.no_grad():
        training.append((net(x) - y).square().mean().item())
        valid.append((net(v) - (4 * v).sin()).square().mean().item())
plt.plot(range(1, 301), training, label="Noisy training")
plt.plot(range(1, 301), valid, label="Clean validation")
plt.xlabel("Update")
plt.ylabel("MSE")
plt.legend()
Path("runs").mkdir(exist_ok=True)
plt.savefig("runs/curves.png")
print("Best validation update", 1 + valid.index(min(valid)))
