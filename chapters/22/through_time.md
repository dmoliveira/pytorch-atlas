# Can a zero memory carry an exploding derivative?

A recurrent network repeatedly updates a hidden state. At the end of a long sequence, an error should tell the network what to change about an early event. Backpropagation through time unfolds the recurrence into a chain of computations, then sends derivatives back through that chain. The hidden values and the derivatives traveling through them can behave quite differently.

Consider the scalar recurrence `hₜ = tanh(w hₜ₋₁)` with no new inputs. Its local derivative with respect to the previous state is `w(1 − hₜ²)`. The derivative of the final state with respect to the initial one is the product of all these factors. The same parameter w occurs at every step, but the activation slope depends on the path through state space.

When the magnitude of each factor is consistently below one, a distant gradient can fade. When the product grows rapidly, a small change near the beginning can cause a large local change at the end. A bounded activation function controls the magnitude of the states. Its repeated composition can still have a very steep slope near a particular starting point.

## Follow two nearby starting conditions

Use `w = 2` and start at zero. The state remains zero exactly. Tanh has unit slope at zero, so the local derivative is two on every step. Compare the derivative with the actual trajectory from a very small positive perturbation.

| Step | State from zero | Derivative at zero | Linear estimate from 0.001 |
| --- | --- | --- | --- |
| 0 | 0 | 1 | 0.001 |
| 1 | 0 | 2 | 0.002 |
| 2 | 0 | 4 | 0.004 |
| 5 | 0 | 32 | 0.032 |
| 10 | 0 | 1024 | 1.024 |

The final estimate exceeds one, which tanh cannot reach for a finite input. The derivative is a local statement. A fixed perturbation eventually becomes too large for the linear approximation along this trajectory. Once a perturbed state moves into saturation, its local slope decreases. The original zero trajectory stays at the steepest point.

### Quick check

Set w to 0.5 and keep the initial state at zero. What is the derivative of the state after four steps with respect to the start?

> Every local factor equals w because the state remains zero. Multiply four such factors.

**0.0625**. The gradient halves four times. The forward state itself remains zero for either choice of weight.

## Reconcile the three printed paths

The lab stores the initial state as a float64 leaf and computes thirty repeated updates. The `slope` accumulator multiplies the local derivatives using detached state values. This keeps the manual calculation separate from the graph used by `autograd.grad`. Both routes estimate the same derivative with respect to the initial state.

Starting from zero, the two weights yield about `0.8³⁰ = 0.00124` and `1.2³⁰ = 237.38`. Starting at 0.5 with the larger weight changes the story. The state moves toward about 0.659. Each saturated local factor is then much smaller than 1.2. The recorded final derivative is around `2.24 × 10⁻⁵`. The weight alone cannot determine gradient growth for a nonlinear trajectory.

## Separate remembering a value from training through it

Run a linear recurrence with a learned weight used at all six steps. Detach the state after the third update in one run. Predict how much of the derivative with respect to the shared weight remains.

```python
import torch

derivatives = []
for truncate in (False, True):
    w = torch.tensor(.5, requires_grad=True)
    h = torch.tensor(1.)
    for t in range(6):
        h = w * h
        if truncate and t == 2:
            h = h.detach()
    grad, = torch.autograd.grad(h, w)
    derivatives.append(grad.item())
    assert h.item() == .5**6
print(derivatives)
assert derivatives == [6 * .5**5, 3 * .5**5]
```

Both final values are one sixty-fourth. The complete graph has six contributions to the weight derivative, each equal to `0.5⁵`. The detached graph keeps only three. Truncation changes the training signal even when the carried value is numerically identical. This is the key tradeoff in cutting long sequences into manageable blocks.

## Explain what gradient clipping can repair

A model receives a parameter gradient vector `[3, 4]`. A training rule clips the total Euclidean norm to at most two. Compute the clipped vector in exact arithmetic. Could this step restore a gradient that already vanished across a long recurrence?

> Compute the norm before changing any coordinate. Apply a common multiplier only when the norm exceeds the limit.

### Worked solution

The original norm is five. Scaling by `2/5` gives `[1.2, 1.6]` and keeps the direction. A gradient already below the threshold is left alone. Clipping can limit damaging large parameter updates. It cannot restore derivative paths through saturated units or reconnect detached history. Inspect gradient sizes across time along with the frequency of clipping before choosing among shorter paths, gated recurrence and different optimization settings.
