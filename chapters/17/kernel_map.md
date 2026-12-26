# How can a straight separator wrap around a circle?

A position sensor reports two coordinates. Observations near the center of a rotating platform belong to one class, and observations near its rim belong to another. Draw a line through the plane and try to put the entire inner ring on one side and the entire outer ring on the other. The geometry makes the failure clear.

The class boundary becomes simple when expressed in squared distance from the center. For a point `x = [a, b]`, radius squared is `a² + b²`. A threshold on this quantity describes a circle in the original plane and a linear rule on suitable transformed features. Feature design changes what a linear model can express.

A polynomial kernel computes an inner product in a transformed space using the original coordinates. For the homogeneous quadratic kernel `K(x,z) = (x · z)²`, an explicit map is `φ(x) = [a², √2 ab, b²]`. The square root factor makes the cross term come out correctly when two transformed vectors meet.

## Expand a kernel entry twice

Take `x = [1, 2]` and `z = [3, −1]`. Their ordinary inner product is `3 − 2 = 1`. Squaring gives one. Now compute the same quantity in the three-coordinate representation.

| Lifted coordinate | Value for x | Value for z | Product |
| --- | --- | --- | --- |
| First square | 1 | 9 | 9 |
| Mixed term | 2√2 | −3√2 | −12 |
| Second square | 4 | 1 | 4 |

Adding the products gives `9 − 12 + 4 = 1`. In general the expansion reads `(ac + bd)² = a²c² + 2abcd + b²d²` when `z = [c, d]`. The mixed coordinate contributes that factor of two. To measure radius alone use weights `[1, 0, 1]`. The extra coordinate allows more general quadratic boundaries, including rotated ellipses.

### Quick check

What is the kernel value for inputs `[2, 1]` and `[1, −2]` under this homogeneous quadratic kernel?

> Compute the original dot product before squaring. These two inputs are perpendicular.

**0**. The two products cancel. In lifted coordinates the dot product also vanishes because the mixed term cancels both square contributions.

## Explain why the two fitted scores should match

The lab creates noisy concentric circles and a stratified split. Before training it checks all cross-products between lifted training rows and lifted test rows against the squared original dot products. This verifies the geometry independently of the optimizer.

A linear SVM in the original plane has limited options. A linear SVM on `lift(x)` and a polynomial SVM configured with degree two, unit gamma and zero offset use the same inner products. The matched solver tolerance helps compare their decision functions rather than just labels. Both achieve perfect accuracy on this particular test split while the original linear model reaches one half.

Perfect accuracy alone would be a weak equality test. Two different decision functions can happen to agree on the signs of fifty points. Comparing real-valued scores is a stronger check of the claimed kernel equivalence.

## Discover a distinction the map erases

Try classifying a point and its exact negative into opposite categories. Check their transformed coordinates and compare their similarities to several reference points. Which information has disappeared?

```python
import numpy as np

x = np.array([[2., -3.], [-2., 3.]])
a, b = x.T
lifted = np.column_stack([a*a, np.sqrt(2)*a*b, b*b])
refs = np.array([[1., 0.], [2., 1.], [-4., 2.]])
kernel = (x @ refs.T) ** 2
print(lifted, kernel)
np.testing.assert_allclose(lifted[0], lifted[1])
np.testing.assert_allclose(kernel[0], kernel[1])
assert np.sign(x[0, 0]) != np.sign(x[1, 0])
```

Every squared or paired product is unchanged by negating both coordinates. The two rows have identical representations. A classifier based only on these features cannot give them different labels. Adding the original linear coordinates would restore the lost sign information. More dimensions can still mean less information about a particular distinction.

## Move the center of the target ring

The platform is recalibrated. Its center moves from the origin to `[2, −1]` and the desired radius is 3. Expand the new boundary and decide whether the three original lifted coordinates plus a bias can represent it. Give two repairs.

> Expand `(a − 2)² + (b + 1)² − 9`. Identify the terms missing from the original map.

### Worked solution

The expression becomes `a² + b² − 4a + 2b − 4`. The original lift and an intercept can provide the squares and the constant. They lack the two linear terms. Subtract the known center before applying the lift, or append `a` and `b` as original features and learn the corresponding weights. A degree-two polynomial kernel with a positive offset also includes lower-order terms. If the center must be estimated, fit it using training data only.
