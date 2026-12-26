"""Learn the XOR boundary

A device raises an alert when exactly one of two switches is on. The positive corners of the unit square lie across a diagonal. No straight line can separate both from the two negative corners.

A hidden layer projects the input into several directions. ReLU clips each negative activation to zero and creates bends in the decision boundary. A final linear layer combines those responses into a logit. Binary cross entropy with logits handles the probability conversion internally.

In the listed input order, which of the four probabilities should approach one? What shape should the logits have?

Only the rows [0, 1] and [1, 0] light the lamp. The desired probabilities are near 0, 1, 1, 0. Each of the four rows needs one binary logit, so the prediction and target both have shape [4, 1].

Remove ReLU. Explain the failure even if the hidden layer grows to 256 units.

Composing affine maps yields one affine map, since C(Ax + b) + d = CAx + Cb + d. Width alone cannot bend the boundary.

Which logit corresponds to probability 0.5?|0|0.5|1

The sigmoid of zero is one half, so sign gives the decision at this threshold.

PyTorch · Layers and nonlinear activations|https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html
"""

import torch
from torch import nn

torch.manual_seed(3)
x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
opt = torch.optim.Adam(net.parameters(), lr=0.05)
for _ in range(200):
    loss = nn.BCEWithLogitsLoss()(net(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
print(net(x).sigmoid().detach().flatten())
assert ((net(x) > 0) == y.bool()).all()
