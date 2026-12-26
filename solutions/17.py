"""Classify rings in one more dimension

Write radial_rule(points, weights) for a floating tensor [N, 2] and four floating weights [a, b, c, bias]. Lift each point to (x, y, x² + y²), apply the affine rule, and return a pair (scores, positive). Both outputs are vectors of length N. A zero score belongs to the positive class. Use tensor arithmetic that keeps scores differentiable with respect to the input coordinates.

Separate the linear term from the squared radius. Pay attention to which dimension you sum over.

With a = b = 0, c = 1 and bias = −4, the zero set is a circle of radius two in the original plane. The same set is a horizontal slice through a paraboloid in the lifted space. The gradient of the score is (a + 2cx, b + 2cy).
"""

import torch


def radial_rule(points, weights):
    scores = points @ weights[:2] + weights[2] * points.square().sum(1) + weights[3]
    return scores, scores >= 0


def check(fn):
    points = torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, -3.0]], requires_grad=True)
    scores, mask = fn(points, torch.tensor([0.0, 0.0, 1.0, -4.0]))
    torch.testing.assert_close(scores, torch.tensor([-4.0, 0.0, 5.0]))
    torch.testing.assert_close(
        mask,
        torch.tensor([False, True, True]),
        msg="The zero contour belongs to the positive side.",
    )
    torch.testing.assert_close(torch.autograd.grad(scores.sum(), points)[0], 2 * points)
    one, positive = fn(points[:1] + 1, torch.tensor([-1.0, 3.0, -1.0, -2.0]))
    torch.testing.assert_close(one, torch.tensor([-2.0]))
    assert not positive.item()
    assert fn(points[:0], torch.ones(4))[0].shape == (0,)


if __name__ == "__main__":
    check(radial_rule)
    print("Reference checks passed for radial_rule.")
