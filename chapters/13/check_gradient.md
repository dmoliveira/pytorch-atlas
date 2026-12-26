# How can two loss evaluations test a million derivatives?

You write a custom differentiable operation. Its forward values look right and the backward pass returns the expected tensor shape. A missing constant factor would survive both tests. Numerical differentiation gives an independent check using only evaluations of the original function.

For a scalar loss `L(w)` and a direction `u`, define a one-variable function `g(t) = L(w + tu)`. The chain rule gives `g′(0) = ∇L(w) · u`. Approximate that slope with the centered difference `(L(w + hu) − L(w − hu)) / (2h)`. This reduces a check of a large gradient to a comparison of two scalars computed through different routes.

The two forward evaluations have a cost independent of how many coordinates you perturb together, apart from evaluating the model itself. A single projection cannot certify every component. Any error perpendicular to the chosen direction disappears in the dot product. Use several directions and check selected coordinate axes to locate a discrepancy.

## Separate approximation error from a wrong derivative

Take `L(w) = w³` at `w = 2`. The exact derivative is 12. Expanding the centered difference gives `((2 + h)³ − (2 − h)³) / (2h) = 12 + h²`. The linear terms survive, the even terms cancel and the cubic remainder creates a predictable error.

| Step h | Centered slope | Error against 12 | Error against 11 |
| --- | --- | --- | --- |
| 0.1 | 12.01 | 0.01 | 1.01 |
| 0.01 | 12.0001 | 0.0001 | 1.0001 |
| 0.001 | 12.000001 | 0.000001 | 1.000001 |

A tenfold decrease in step reduces the ideal approximation error by a factor of one hundred. The candidate 11 keeps a discrepancy near one. At very small steps floating-point rounding can dominate, because the two loss values become nearly equal. A sweep of step sizes shows the region where the check is informative.

### Quick check

For this cubic, what absolute error would the centered difference have in exact arithmetic at step 0.02?

> Use the exact remainder obtained from expanding the two cubes.

**0.0004**. The remainder is the square of 0.02. Numerical rounding can add a further small discrepancy on a computer.

## Diagnose the missing factor in the program

The loss is the mean of three squared sines. Differentiating `sin²(wᵢ)` gives `2 sin(wᵢ) cos(wᵢ)`. The first candidate includes the derivative of sine and the averaging denominator but lacks the two from squaring. The corrected version doubles the vector. Both are projected onto the same normalized direction.

The reported error for the corrected expression falls from roughly `4.6 × 10⁻⁵` at step 0.1 to about `4.6 × 10⁻¹¹` at step 0.0001. At step `10⁻¹³` the error rises again. Float64 postpones cancellation without eliminating it. The assertion uses a moderate step where the two candidates are clearly separated. For very small expected derivatives inspect absolute error as well as relative error.

## Construct a direction that hides a bug

Use the loss `L(w) = sum(w²)` and add an incorrect vector to the true derivative. Design two unit directions, one blind to the error and another aligned with it.

```python
import torch

w = torch.tensor([1., 2.], dtype=torch.float64)
wrong = 2 * w + torch.tensor([1., -1.])
directions = w.new_tensor([[1., 1.], [1., -1.]]) / 2**.5
h = 1e-4
plus = (w + h * directions).square().sum(1)
minus = (w - h * directions).square().sum(1)
error = ((plus - minus) / (2 * h) - directions @ wrong).abs()
print(error.tolist())
torch.testing.assert_close(error, w.new_tensor([0., 2**.5]), atol=1e-9, rtol=0)
```

The first projection adds the two erroneous components and cancels them. The second subtracts them, exposing a discrepancy of √2. If the model has stochastic layers, first make the forward evaluations reproducible. Otherwise two different dropout masks can dominate the tiny perturbation you are measuring.

## Explain a failed check at a ReLU corner

A custom ReLU returns a derivative of zero at an exact input of zero. A centered difference at that input returns 0.5 for every positive step. Should you change the implementation to match the numerical check? Propose a diagnostic.

> Evaluate both one-sided slopes at zero, then move the test point away from the corner.

### Worked solution

The right derivative is one and the left derivative is zero. There is no unique ordinary derivative at the corner. A centered difference averages the two slopes while the implementation uses a chosen boundary convention. Verify the convention separately. Test the smooth regions with inputs far enough from zero that neither perturbation crosses the corner. For a larger network, log which ReLU units change sign across the perturbation and repeat the test with a smaller step or a different input.
