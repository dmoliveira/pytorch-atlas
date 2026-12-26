"""Catch a missing factor with a gradient check

A fast backward kernel gives the right shape and trains without crashing. How do you know its scale is right? Compare a directional derivative with the change in loss after nudging all weights along a fixed unit vector. Two forward evaluations test many coordinates at once.

There is a planted mistake in the candidate derivative. Use double precision, centered differences and a smooth loss. A large step approximates the slope of a chord. A very small step subtracts nearly equal floating-point numbers. Sweep the step size and look for agreement between these extremes. Repeat with independent directions before trusting a real kernel.

Which candidate should agree with the numerical slope at a step of 0.0001?

The corrected expression includes the factor two from differentiating a square. At this step size it should agree to many decimal places. The faulty expression gives half the slope.

Replace mean by sum in the loss. Adapt the correct derivative and check it in three random directions.

Remove division by the vector length in the derivative. With a sum, each term has unit weight. Directions orthogonal to the error can hide a bug, so repeat the probe.

Why might an incorrect gradient pass one directional test?|Its error is orthogonal to the probe|A unit direction eliminates every scaling error|Double precision disables differentiation

Each test observes one projection of the error. A small projection does not bound the entire vector.

Stanford CS231n · Gradient checks|https://cs231n.github.io/neural-networks-3/
"""

import torch

w = torch.tensor([0.2, -0.8, 1.4], dtype=torch.float64)
u = torch.tensor([2, 1, -2], dtype=w.dtype)
u = u / u.norm()


def loss(v):
    return v.sin().square().mean()


candidate = w.sin() * w.cos() / len(w)
correct = 2 * candidate
for h in (1e-1, 1e-4, 1e-7, 1e-13):
    slope = (loss(w + h * u) - loss(w - h * u)) / (2 * h)
    errors = [(slope - g @ u).abs().item() for g in (candidate, correct)]
    print(f"h={h:g}   candidate {errors[0]:.2e}   corrected {errors[1]:.2e}")
    if h == 1e-4:
        assert errors[1] < 1e-7 < errors[0]
