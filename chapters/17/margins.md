# How far is a correctly classified point from trouble?

A classifier draws a straight line separating two types of parts. Several lines give perfect training accuracy. If a measurement moves slightly, one of those boundaries might change a prediction immediately while another leaves a wide buffer. A support vector machine makes that buffer part of the fitting objective.

For a score `f(x) = w · x + b` and label `y` equal to plus or minus one, the signed score is `y f(x)`. Its sign indicates whether the point is correctly classified. To obtain signed geometric distance from the decision boundary, divide by `‖w‖`. This corrects for the fact that scaling both weights and bias by the same positive constant changes scores without moving the boundary.

The usual soft-margin objective combines `0.5 ‖w‖²` with a cost coefficient `C` times the sum of hinge losses. A point’s hinge loss is `max(0, 1 − y f(x))`. It charges for points inside the unit-score margin, even when their class prediction is correct. The weight penalty favors a wider separation between the parallel score planes at −1 and +1.

## Distinguish sign, hinge loss and distance

Use the score `f(x) = 2x₁ − 1`. The decision boundary is at `x₁ = 0.5`. The weight norm is two, so a signed score of one corresponds to half a unit of geometric distance. Inspect four labeled observations.

| First coordinate | Label | Signed score | Hinge loss | Signed distance |
| --- | --- | --- | --- | --- |
| −0.5 | −1 | 2 | 0 | 1 |
| 0.25 | −1 | 0.5 | 0.5 | 0.25 |
| 0.4 | +1 | −0.2 | 1.2 | −0.1 |
| 1.0 | +1 | 1 | 0 | 0.5 |

The second row is correct but still incurs loss. The third row has the wrong sign and incurs more than one. The planes at scores −1 and +1 are one unit apart. This is a geometric width in the coordinates used for training. Rescaling a feature can change what a unit distance represents physically.

### Quick check

For a positive point at `x₁ = 0.8`, what is the hinge loss under this same score?

> Compute twice the coordinate minus one. Compare the signed score with the required margin of one.

**0.4**. The score is 0.6 and the label is positive. The point is correctly classified and still short of the margin by 0.4.

## Read the two soft-margin fits

The lab places most positive points to the right, with one positive point at `[−1.4, 0]` near the negative group. A low penalty for violations allows a broad margin and tolerates some hinge loss. With a larger penalty the fitted line moves to separate the exceptional point, shrinking the displayed margin width.

The reported small-C width is about 5.075 with total hinge loss near 2.204. At `C = 20` the width is about 0.6 and the observed hinge loss is nearly zero. `support_` returns the training row indices with active dual contributions. Points far outside the margin generally have no such contribution. The explicit dot-product check confirms the orientation of the learned decision scores.

The two solutions are trained under different objectives. Comparing just their penalized objective values would also change the multiplier attached to errors. Use held-out predictions under a common metric to choose C.

## Scale a separator after fitting

Multiply a separator by four while leaving the data fixed. Predict whether the classifications, signed distances and hinge losses will agree. This tests why a large score alone is weak evidence of a large geometric margin.

```python
import torch

x = torch.tensor([.25, .4, 1.])
label = torch.tensor([-1., 1., 1.])
signed = label * (2*x - 1)
scaled = 4 * signed
before = (1 - signed).relu()
after = (1 - scaled).relu()
print(before.tolist(), after.tolist())
assert torch.equal(signed.sign(), scaled.sign())
torch.testing.assert_close(signed / 2, scaled / 8)
assert not torch.allclose(before, after)
```

The mildly correct point’s loss falls from 0.5 to zero, while the misclassified point’s loss grows from about 1.2 to 1.8. The boundary stays put. The squared weight norm increases sixteenfold. Optimizing the norm and hinge loss jointly gives the otherwise arbitrary score scale a role in the model.

## Select the better candidate at two costs

Two candidate separating functions have pairs of values `(‖w‖², total hinge)` equal to `(2, 4)` and `(10, 1)`. Derive the value of C where their objectives match. Which candidate wins at C equal to 0.5 and at C equal to 3?

> Write one affine expression in C for each candidate and find where the lines intersect.

### Worked solution

The objectives are `1 + 4C` and `5 + C`. Equality requires `3C = 4`, so the crossover is four thirds. At 0.5 the objectives are 3 and 5.5. At 3 they are 13 and 8. The first candidate is preferred at the lower cost and the second at the higher one. This comparison ranks only the two proposed functions. A fitted SVM searches a much larger family.
