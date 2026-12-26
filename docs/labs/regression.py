"""Fit a calibration line

A sensor reports a voltage x. A reference instrument gives y = 2x + 1. A linear layer can model a gain and an offset. Before training, write down the expected values of both parameters.

For every update, evaluate the mean squared residual, erase old gradients, backpropagate and let stochastic gradient descent change the parameters. Here every update uses the full dataset. Matching shapes prevents an accidental matrix of pairwise residuals.

What slope and intercept can give zero error? What should the fitted model predict at x = −0.5?

The target is exactly 2x + 1. A weight of 2 and bias of 1 give a prediction of zero at −0.5. A small positive loss after training can reflect both the finite update count and floating-point rounding.

Remove the bias and predict the smallest attainable mean squared error on this symmetric grid.

The best slope is still 2 because x has mean zero. A constant residual of one remains at every point, so the MSE is one.

Why keep the target shaped [N, 1]?|It aligns each prediction with one label|It disables autograd|It makes the model nonlinear

An [N] target and [N, 1] prediction can broadcast to [N, N].

PyTorch · Fitting a model by minimizing loss|https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
"""

import torch

torch.manual_seed(7)
x = torch.linspace(-1, 1, 32)[:, None]
y = 2 * x + 1
model = torch.nn.Linear(1, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.2)
for _ in range(100):
    loss = (model(x) - y).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
print(model.weight.item(), model.bias.item(), loss.item())
assert loss.item() < 1e-6
