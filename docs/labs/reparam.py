"""Differentiate through a random draw

A variational encoder predicts a mean and log variance. To sample a latent value, draw independent standard normal noise and transform it as z = mean + exp(log variance / 2) × noise. Moving uncertainty into a parameter-free draw leaves a differentiable path from the sample back to the encoder.

Use z² as a simple loss. Under a normal distribution its expectation is mean² plus variance, so the population derivatives are 2 times the mean and the variance itself. Compare these exact answers with sample estimates. A standard-normal prior also gives a closed-form KL penalty.

At mean 0.7 and log variance zero, what are the two population derivatives?

The expectation is μ² + exp(log variance). Its derivatives are 2μ = 1.4 and exp(0) = 1. The sample estimates should be close.

Replace every noise sample with zero. What happens to the estimated derivative of the reconstruction loss with respect to log variance?

Every sample becomes exactly the mean. The reconstruction term loses its dependence on log variance, so that gradient vanishes. The KL term may still contribute a variance gradient if included.

Why halve the log variance before exponentiation?|The noise multiplier is a standard deviation|It forces a zero mean|The loss has two derivatives

The standard deviation is the square root of the variance. Taking a square root multiplies its logarithm by one half.

Kingma & Welling · Auto-Encoding Variational Bayes (2013)|https://arxiv.org/abs/1312.6114
"""

import torch

torch.manual_seed(4)
mu = torch.tensor(0.7, requires_grad=True)
logvar = torch.tensor(0.0, requires_grad=True)
noise = torch.randn(100000)
z = mu + (logvar / 2).exp() * noise
sample = torch.autograd.grad(z.square().mean(), (mu, logvar))
exact = torch.stack((2 * mu, logvar.exp())).detach()
kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar)
print("sample gradient", torch.stack(sample))
print("population", exact, "KL", round(kl.item(), 4))
torch.testing.assert_close(torch.stack(sample), exact, rtol=0, atol=0.03)
