# Why would the next tree learn an error instead of a label?

A small regression tree captures the broad trend of a noisy signal. Its predictions still underestimate one region and overshoot another. Training another tree directly on the same targets could reproduce the same mistakes. Gradient boosting gives the next tree a new job. Estimate a correction to the current ensemble.

For one observation with prediction `F(x)` and target `y`, consider half the squared error. Its derivative with respect to the prediction is `F(x) − y`. The negative derivative is the residual `y − F(x)`. Fitting a tree to these residuals seeks a direction that reduces the current loss. The update is `F_new(x) = F(x) + ηh(x)`, with learning rate `η`.

The fitted tree only approximates the requested correction. Its leaves group observations and assign a common value to each group. For squared error, the best leaf value is the mean residual of the observations in that leaf. The ensemble becomes a sum of simple functions, each responding to what earlier functions left unresolved.

## Calculate the first residual tree

Take four ordered inputs with targets 1, 3, 7 and 9. Start with the training mean, five. A stump groups the first two and last two observations. The mean residual in each group is −3 and +3 respectively. Apply half the proposed correction.

| Target | Initial score | Residual | Tree output | Updated score |
| --- | --- | --- | --- | --- |
| 1 | 5 | −4 | −3 | 3.5 |
| 3 | 5 | −2 | −3 | 3.5 |
| 7 | 5 | 2 | 3 | 6.5 |
| 9 | 5 | 4 | 3 | 6.5 |

Before the update the squared errors sum to 40, for MSE 10. Afterward they are 6.25, 0.25, 0.25 and 6.25, giving MSE 3.25. With a full step the two predictions would be 2 and 8. The remaining within-leaf variation would still give MSE one. Additional splits can describe that finer structure.

### Quick check

Use the original residual tree but reduce the learning rate to 0.2. What prediction does the last observation receive after one update?

> Begin from the common score five. The right-hand leaf suggests adding three before shrinkage.

**5.6**. Only one fifth of the proposed change is applied. Subsequent trees will fit a new residual vector.

## Read the training and validation paths separately

The lab generates 200 noisy samples from a sine function. It reserves the final sixty for validation and initializes the entire prediction array from the first 140 targets. Updating predictions for every row is convenient. Only the fitting rows appear in `tree.fit`, so validation targets do not influence the learned residual values.

At each iteration the code records the error before adding another tree. Step zero therefore describes the constant model. The depth-two tree receives `y[:cut] − pred[:cut]`. Its output is multiplied by 0.2 and added to all predictions. The final break makes the last report correspond to eighty trees.

Training MSE drops throughout the recorded run. Validation MSE is around 0.031 after twenty trees and 0.038 after eighty. The extra training fit is real. Whether it improves future predictions is a separate empirical question. Choose the stopping point using validation and assess the selected procedure on unseen data.

## Prove when this correction lowers training loss

For the fixed leaves above, compare several step sizes, including one that overshoots. Use the dot product between the residual and the fitted tree to explain the resulting curve.

```python
import numpy as np

r = np.array([-4., -2., 2., 4.])
h = np.array([-3., -3., 3., 3.])
rates = np.array([0., .5, 1., 2., 3.])
mse = ((r[None, :] - rates[:, None] * h)**2).mean(1)
print(mse)
assert r @ h == h @ h
np.testing.assert_allclose(mse, [10., 3.25, 1., 10., 37.])
```

Because the tree predicts the residual mean in every leaf, `r · h = h · h`. Expanding the new squared norm gives `‖r‖² − η(2 − η)‖h‖²`. For nonzero h and rates strictly between zero and two this specific training error decreases. The same algebra need not hold on held-out observations or for arbitrary loss functions.

## Adapt the idea to binary outcomes

A binary classifier predicts logits and uses logistic cross-entropy. Its derivative with respect to one logit is `p − y`, where p is the sigmoid probability. For labels `[1, 0, 1]` and current probabilities `[0.9, 0.8, 0.2]`, derive the next tree’s negative-gradient targets. Explain where to add its predictions.

> Reverse the derivative sign and distinguish the real-valued score from the probability reported to a user.

### Worked solution

The requested corrections are `[0.1, −0.8, 0.8]`. The model is already close on the first positive. The other two examples require larger moves in opposite directions. Fit the tree to these corrections in a first-order implementation, add its scaled output to the logits and then apply sigmoid again. Directly adding unrestricted real numbers to probabilities could leave the valid range. More elaborate implementations can also use curvature to choose leaf updates.
