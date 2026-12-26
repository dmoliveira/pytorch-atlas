"""Exercise 26 · Make a Gaussian sample differentiable

Implement sample_and_kl(mu, logvar, eps) for [batch, latent] floating tensors of means, log variances and supplied standard-normal draws. Return the sample z and a vector containing the analytic KL divergence of each diagonal Gaussian to a standard normal. Sum over latent dimensions only. Use the supplied noise and preserve gradients to mu and logvar.

Hint — The standard deviation is exp(logvar / 2). For one dimension the divergence is half of mean squared plus variance minus one minus log variance.
"""

import math

import torch


class PendingExercise(Exception):
    pass


def sample_and_kl(mu, logvar, eps):
    raise PendingExercise  # Replace this line with your implementation.


def check(fn):
    mu = torch.tensor([[0.0, 0.0], [1.0, -2.0]], requires_grad=True)
    lv = torch.tensor([[0.0, 0.0], [math.log(4.0), 0.0]], requires_grad=True)
    eps = torch.tensor([[1.0, -1.0], [2.0, 3.0]])
    z, kl = fn(mu, lv, eps)
    torch.testing.assert_close(z, torch.tensor([[1.0, -1.0], [5.0, 1.0]]))
    torch.testing.assert_close(
        kl,
        torch.tensor([0.0, 0.5 * (8 - math.log(4.0))]),
        msg="Sum dimensions within each example, leaving the batch axis.",
    )
    a, b = torch.autograd.grad(z.sum(), (mu, lv))
    torch.testing.assert_close(a, torch.ones_like(a))
    torch.testing.assert_close(b, torch.tensor([[0.5, -0.5], [2.0, 1.5]]))
    one = torch.zeros(1, 1)
    assert fn(one, one, one)[1].shape == (1,)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(sample_and_kl)
    except PendingExercise:
        print("Pending. Implement sample_and_kl and run again.")
    else:
        print("Checks passed for sample_and_kl. Add one test of your own.")
