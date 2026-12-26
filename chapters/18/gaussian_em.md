# How much should an ambiguous point move each cluster?

A temperature trace comes from two operating modes. Some observations lie close to the center of one mode. Others fall between them. Assigning every point to exactly one mode can hide that ambiguity. A Gaussian mixture model represents the distribution as a weighted combination of several bell-shaped densities and lets each observation contribute fractionally to each component.

Component k has a mean, a variance and a mixing mass `πₖ`. The masses sum to one and express how common the components are before examining a particular value. For a measurement `x`, multiply each component’s density at x by its mass. Dividing each product by the sum of all products gives the conditional probability of membership under the fitted model, called the responsibility.

Expectation maximization, EM, alternates two calculations. In the E-step estimate the responsibilities using the current parameters. In the M-step treat those fractions as weights and recompute component masses, means and variances. This gives a principled way to use uncertain assignments instead of forcing each point into one group immediately.

## Normalize weighted densities by hand

Take two components A and B with masses 0.75 and 0.25. At a particular observation, A has density 0.1 and B has density 0.6. These values are density heights, so their units depend on how the measurement is expressed. Only after normalization do we have membership probabilities.

| Component | Mass | Density | Product | Responsibility |
| --- | --- | --- | --- | --- |
| A | 0.75 | 0.1 | 0.075 | 1/3 |
| B | 0.25 | 0.6 | 0.150 | 2/3 |

The total mixture density at the observation is 0.225. Component B is less common in advance, yet its larger density gives it two thirds of this observation’s weight. To update B’s mean, add two thirds of the observed value to its weighted sum and two thirds to its effective count. Repeat for every point before dividing.

### Quick check

Keep the masses at 0.75 and 0.25. If both components assign the same positive density to a different observation, what responsibility does A receive?

> The common density appears in both weighted products and their sum.

**0.75**. Equal likelihoods leave the prior mass ratio unchanged. A geometric midpoint implies equal densities only under additional assumptions such as equal variances.

## Follow the log-space calculation in the program

The observations form a nine-by-one column and the two means form a length-two row. Broadcasting produces a nine-by-two table of log densities. The normal density function takes a standard deviation, so the program passes the square root of the stored variance. Adding log masses gives the log of each weighted density.

`logsumexp` combines the components without first materializing extremely small densities. Subtracting that row normalizer and exponentiating gives responsibilities. The zero observation starts at equal responsibility because the initial masses and variances match and its distances to the means are equal. As the estimated parameters change, the recorded responsibility of the second component rises to about 0.577.

The variance update uses distances from the newly computed means. The small floor guards against a collapsing variance. Monitor the likelihood, effective counts and scales together. A high likelihood from one extremely narrow component on an isolated point can be a poor explanation of new data.

## Recover a mean from fractional counts

Use three observations and a fixed responsibility table. Compute one mean update, then compare it with hard assignments obtained by taking the larger responsibility in each row.

```python
import numpy as np

x = np.array([0., 4., 10.])
r = np.array([[1., 0.], [.25, .75], [0., 1.]])
mass = r.sum(0)
soft = (r.T @ x) / mass
label = r.argmax(1)
hard = np.array([x[label == k].mean() for k in range(2)])
print(mass, soft, hard)
np.testing.assert_allclose(soft, [.8, 52/7])
np.testing.assert_allclose(hard, [0., 7.])
np.testing.assert_allclose(mass @ soft, x.sum())
```

The first component receives a quarter of the value four and moves from zero to 0.8. The second receives the remaining three quarters and moves to about 7.43. The final assertion checks conservation of the weighted sum because each row distributes exactly one unit of responsibility.

## Explain a label swap across restarts

Two runs return the same mixture likelihood and density curve. One assigns the left component ID zero and the other assigns it ID one. Is this evidence of a different clustering? Design a comparison and explain why a third run could still yield a genuinely different fit.

> Write the mixture density as a sum. Consider what changes if every component parameter and its associated responsibility column move together.

### Worked solution

Permuting the component labels leaves the mixture sum unchanged. Align one-dimensional components by mean or match their parameter sets before comparing responsibilities. Compare predicted densities on a common grid and held-out log likelihood as additional checks. EM can settle at distinct local solutions under different initializations. A fit with materially different densities or component scales after alignment deserves inspection even when the final training likelihoods are similar.
