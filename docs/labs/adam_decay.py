"""Separate weight decay from the gradient

Two parameters start at one and ten. Give both an explicit zero data gradient. With coupled L2 regularization, Adam sees the penalty inside its adaptive moments. On the first step, ignoring epsilon, normalization almost cancels the size of each positive penalty gradient.

AdamW applies multiplicative shrinkage separately from the loss update. With learning rate 0.1 and decay 0.2, each coordinate retains 98 percent of its value on this step. A missing gradient is a different condition. PyTorch optimizers usually skip parameters whose grad is None, so assign an actual zero tensor in this experiment.

Which optimizer will subtract nearly the same absolute amount from both starting values?

Adam with coupled regularization subtracts approximately 0.1 from each positive weight in this first step. AdamW subtracts 0.02 from the first weight and 0.2 from the second.

Replace the explicit zero tensor with None and run a fresh optimizer. Compare its state and parameters.

Both optimizers skip the parameter in this test. It stays at [1, 10] and no per-parameter moment buffers are initialized. Disable the final numeric assertions when testing this change.

In the AdamW example, how much does the parameter starting at ten shrink?|0.2|0.02|2

The decoupled update subtracts learning rate times decay times the current value, which is 0.1 × 0.2 × 10.

Loshchilov & Hutter · Decoupled Weight Decay Regularization (2017)|https://arxiv.org/abs/1711.05101
"""

import torch

for optimizer in (torch.optim.Adam, torch.optim.AdamW):
    p = torch.nn.Parameter(torch.tensor([1.0, 10.0]))
    before = p.detach().clone()
    opt = optimizer([p], lr=0.1, weight_decay=0.2)
    p.grad = torch.zeros_like(p)
    opt.step()
    drop = before - p.detach()
    print(optimizer.__name__, "absolute", drop, "relative", drop / before)
    expected = (
        before * 0.02 if optimizer is torch.optim.AdamW else torch.full_like(p, 0.1)
    )
    torch.testing.assert_close(drop, expected)
