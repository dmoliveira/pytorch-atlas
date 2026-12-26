# How can a single mistake rotate a decision boundary?

A perceptron predicts the sign of a weighted sum. Its learning rule is local enough to simulate with pencil and paper. Show it one labeled point. When the current score has the wrong sign or lands exactly on the boundary, move the weight vector in a direction that improves that example’s signed score.

Use labels `y ∈ {−1, +1}` and append a constant one to each feature vector so the last coefficient acts as an intercept. The signed score is `m = y(w · x)`. Positive means the classifier is on the correct side. In this lesson a zero score also triggers an update, avoiding an arbitrary tie at initialization.

For an update `w_new = w + yx`, the same example’s signed score becomes `m + ‖x‖²` because the squared label is one. The update always helps that example. For a different point `z` with label `t`, its signed score changes by `ty(x · z)`. Depending on directions and labels, fixing one point can undo a previous success.

## Follow one pass through a one-dimensional problem

Use one measured coordinate plus the constant bias. Three examples have coordinates −2, 1 and 3 with labels −1, −1 and +1. Begin at `w = [0, 0]` and visit them in that order.

| Coordinate | Label | Score before | Signed score | Weights after |
| --- | --- | --- | --- | --- |
| −2 | −1 | 0 | 0 | 2, −1 |
| 1 | −1 | 1 | −1 | 1, −2 |
| 3 | +1 | 1 | 1 | 1, −2 |

The first update adds `−1 × [−2, 1]`. At coordinate 1, the updated score is 1, wrong for label −1. Subtracting `[1, 1]` places the boundary at coordinate 2. A fresh pass finds all three signed scores positive. Many lines could separate these examples. The particular solution depends on presentation order and initialization.

### Quick check

Using the final weights `[1, −2]`, what signed score does coordinate −2 receive with label −1?

> Evaluate the raw affine score first. Multiply it by the negative label.

**4**. The raw score is −4 and the negative label makes its signed score positive. The point lies on the correct side.

## Compare the AND and XOR traces

The lab represents each pair of bits as a three-entry row with the constant last. The first negative example updates only the intercept. For AND the positive example at `[1, 1]` can be isolated by a line. The recorded run eventually finds an epoch with zero updates, and its final signed scores are all strictly positive.

For XOR, the two positive corners lie on opposite ends of one diagonal. The negative corners occupy the other diagonal. Both pairs have the same midpoint. An affine score at that midpoint would need to be both positive and negative if each pair were strictly separated. The contradiction rules out a perfect linear solution. The recorded return to all-zero weights each epoch is a consequence of this order and update rule. Other orders can produce other cycles.

## Build a separable problem that needs more than one pass

Change only the order of the three one-dimensional examples above. Record the number of updates on each pass and the final parameters. Test separation directly on all original examples.

```python
import numpy as np

x = np.array([[-2, 1], [1, 1], [3, 1]])
y = np.array([-1, -1, 1])
for order in ([0, 1, 2], [2, 1, 0]):
    w = np.zeros(2, dtype=int)
    history = []
    for _ in range(30):
        count = 0
        for i in order:
            if y[i] * (x[i] @ w) <= 0:
                w += y[i] * x[i]
                count += 1
        history.append(count)
        if count == 0:
            break
    print(history, w.tolist())
    assert history[-1] == 0 and (y * (x @ w) > 0).all()
```

The first order reaches `[1, −2]` after two updates. In the second order the initial positive example moves the intercept up. Subsequent corrections must reduce it enough to separate the middle point. Compare the update histories before attributing a longer run to an impossible task. A finite iteration limit alone cannot prove nonseparability.

## Derive a convergence bound

Assume every augmented input has norm at most `R`. A unit vector `u` satisfies `y(u · x) ≥ γ > 0` on every example. Starting from zero, show why the number of perceptron updates cannot exceed `(R / γ)²`.

> Bound progress along u from below. Then expand the squared norm of the new weight and use the condition that triggered the update.

### Worked solution

Each update increases `u · w` by at least `γ`. After M updates the projection is at least `Mγ`. Expanding the norm gives `‖w + yx‖² = ‖w‖² + 2y(w · x) + ‖x‖²`. The middle term is nonpositive on an update, so the squared norm grows by at most `R²`. Thus `Mγ ≤ ‖w‖ ≤ R√M` by the unit-vector projection bound. Dividing and squaring yields the claim for positive M. XOR lacks the required positive margin.
