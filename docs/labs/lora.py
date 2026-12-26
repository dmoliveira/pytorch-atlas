"""Train and merge a low-rank adapter

Keep a large linear map W fixed and train an update BA where A compresses the input to rank r and B expands it to the output width. Initializing B to zero preserves the original model on the first forward pass. A random A breaks symmetry and lets B receive a gradient.

Create a synthetic target differing from the base by a rank-two map. Train only the adapter with scale one. At inference add its product to the frozen matrix once. Verify on new inputs that merged and unmerged predictions agree, then separately measure whether either prediction fits the target. These are different tests.

With 16 inputs, 12 outputs and rank two, how many weights can the adapter train? How many would a full update need?

There are 2 × 16 + 12 × 2 = 56 trainable entries in the two factors, compared with 12 × 16 = 192 entries for a full update.

Initialize both factors to zero. Inspect their gradients on the first backward pass and explain why optimization stalls.

Each factor’s derivative contains the other factor. When both are zero their gradients both vanish, even though the target differs from the base. One random factor makes the first update possible.

What does successful merging prove?|The two ways of applying the learned update are numerically consistent|The adapter recovered every target|The base was trained from scratch

Matrix multiplication distributes over addition. Agreement tests the implementation and says nothing on its own about task quality.

Hu et al. · LoRA, Low-Rank Adaptation of Large Language Models (2021)|https://arxiv.org/abs/2106.09685
"""

import torch
from torch import nn

torch.manual_seed(20)
base = torch.randn(12, 16)
target = base + torch.randn(12, 2) @ torch.randn(2, 16)
x, test = torch.randn(128, 16), torch.randn(32, 16)
a = nn.Parameter(0.1 * torch.randn(2, 16))
b = nn.Parameter(torch.zeros(12, 2))
opt = torch.optim.Adam([a, b], lr=0.05)


def adapted(x):
    return x @ base.T + (x @ a.T) @ b.T


for _ in range(300):
    loss = (adapted(x) - x @ target.T).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
with torch.no_grad():
    merged = base + b @ a
    torch.testing.assert_close(adapted(test), test @ merged.T, atol=1e-5, rtol=1e-5)
    print("trainable", a.numel() + b.numel(), "full", base.numel())
    print(f"target MSE {(adapted(test) - test @ target.T).square().mean():.7f}")
    print(f"merge max error {(adapted(test) - test @ merged.T).abs().max():.2g}")
