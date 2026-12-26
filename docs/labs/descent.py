"""Choose a learning rate

Suppose a motor controller needs a gain w close to 3. On the loss (w − 3)² the derivative is 2(w − 3). Subtracting the derivative times a step size η leaves the new error equal to (1 − 2η) times the old error.

A factor between zero and one shrinks error monotonically. A negative factor alternates sides. Its absolute value decides whether the sequence converges. This exact boundary belongs to this particular curvature.

The loss is (w − 3)² and w starts at zero. What are the first two iterates for a learning rate of 0.75?

The derivative is 2(w − 3). The first update gives 0 − 0.75 × (−6) = 4.5, then 4.5 − 0.75 × 3 = 2.25. The signed distance from 3 flips and halves on every step.

Compare rates 0.25, 0.75, 1 and 1.1 for six updates. Find a rate that reaches the minimum in one step.

At 0.5 the factor is zero. At 0.25 and 0.75 the error halves in magnitude. At 1 it oscillates forever and at 1.1 the magnitude grows.

At which rate does this quadratic alternate while converging?|0.75|0.25|1.1

The multiplier is −0.5, so each step crosses the minimum with a smaller error.

PyTorch · Stochastic gradient descent|https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html
"""

import torch

for rate in (0.25, 0.75, 1.0, 1.1):
    w = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.SGD([w], lr=rate)
    path = []
    for _ in range(6):
        opt.zero_grad()
        loss = (w - 3).square()
        loss.backward()
        opt.step()
        path.append(round(w.item(), 4))
    print(rate, path)
