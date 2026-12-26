"""Freeze a feature extractor

Transfer learning reuses a representation while adapting the final mapping. A linear probe asks how much class information a fixed representation already contains. This experiment uses a random stand-in so you can test freezing mechanics without downloading weights.

Disable gradients for the backbone, keep it in evaluation mode and pass the head parameters to the optimizer. Otherwise running statistics can drift even with frozen weights. Compare the full backbone state before and after the update.

How many parameters does the new classification head train? What other state could drift if the feature extractor stayed in training mode?

The new head has 8 × 2 weights and 2 biases, or 18 scalars. Batch normalization can update its running mean, variance and batch counter even with frozen parameters. Evaluation mode keeps those buffers fixed here.

Set the backbone to train mode with the same frozen parameters. Which state entries will move?

Batch normalization changes its running mean, running variance and batch counter. Frozen trainable parameters alone do not freeze those buffers.

What does the linear probe update?|Only the classification head|Every batch norm buffer by design|The input labels

The optimizer holds only head parameters and the backbone stays in eval mode.

PyTorch · Transfer learning for computer vision|https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html
"""

import torch
from torch import nn

torch.manual_seed(1)
body = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU())
body.requires_grad_(False).eval()
before = {k: v.clone() for k, v in body.state_dict().items()}
head = nn.Linear(8, 2)
opt = torch.optim.SGD(head.parameters(), lr=0.1)
x = torch.randn(16, 4)
loss = nn.functional.cross_entropy(head(body(x)), (x[:, 0] > 0).long())
loss.backward()
opt.step()
print(loss.item())
for key, value in body.state_dict().items():
    torch.testing.assert_close(value, before[key])
