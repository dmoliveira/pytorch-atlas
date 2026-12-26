# What survives when a digit has only two coordinates?

An eight-by-eight grayscale image occupies 64 numbers. A two-dimensional scatterplot of handwritten digits needs two coordinates per image. Principal component analysis, PCA, learns directions along which the centered training images vary most. The projection gives a compressed representation and a way to reconstruct an approximation in the original pixel space.

Begin by subtracting the training mean image. Each remaining row describes a deviation from that average. A unit vector in feature space specifies a pattern of pixel changes. A dot product with that vector measures how strongly an image expresses the pattern. Keeping several mutually perpendicular directions avoids counting the same component twice.

The singular value decomposition of the centered data matrix is `X = UΣVᵀ`. The rows of `Vᵀ` form the principal directions in feature space. The squared singular values give the total squared projection onto each direction over the training rows. Taking the first k directions minimizes the summed squared reconstruction residual among k-dimensional linear subspaces of the centered training data.

## Compress a two-sensor trace into one coordinate

Four centered observations lie at `[−3, 0]`, `[3, 0]`, `[0, −1]` and `[0, 1]`. The axes are already principal directions because the cross-products sum to zero. Calculate how much variation each contributes.

| Observation | Horizontal square | Vertical square | Reconstruction using horizontal |
| --- | --- | --- | --- |
| −3, 0 | 9 | 0 | −3, 0 |
| 3, 0 | 9 | 0 | 3, 0 |
| 0, −1 | 0 | 1 | 0, 0 |
| 0, 1 | 0 | 1 | 0, 0 |

Keeping the horizontal axis captures 18 of the 20 squared units of variation, or 90 percent. The total residual square is two. The mean over four observations and two coordinates is `2 / 8 = 0.25`. If the vertical sign were the feature needed to distinguish two important states, this high-variance projection would destroy precisely the information that matters.

### Quick check

Project a new centered observation `[4, 3]` onto the horizontal direction. What is its total squared reconstruction error, before averaging over coordinates?

> Reconstruct the observation with its second coordinate forced to zero. Square the residual length.

**9**. The reconstruction is `[4, 0]`. The horizontal residual vanishes and the vertical residual is three.

## Match the two reported quantities in the program

The digits are divided by sixteen to put pixel values on a common scale. The mean and singular directions are fitted on the training split. The code centers held-out images using the same mean. Multiplying by `basis[:k].T` gives k coordinates per image. Multiplying back and restoring the mean returns 64 coordinates.

At k equal to zero the matrix product reconstructs only the mean image. For eight components, the recorded training variance fraction is about 0.674 and the held-out pixel MSE is about 0.024. These two quantities use different datasets and different units. The training fraction cannot by itself predict the exact test error.

Adding an orthogonal direction removes one additional squared residual component for each image. That explains the monotonic error check even on the held-out rows for these nested bases. At width 64 the complete orthonormal basis recovers the input up to numerical precision.

## Hide the label in the smallest component

Generate centered two-coordinate samples with a high-variance nuisance variable and a tiny class indicator. Keep the first singular direction and compare how much the two classes separate in the compressed space.

```python
import numpy as np

x = np.array([[-10., -.1], [-10., .1], [10., -.1], [10., .1]])
label = x[:, 1] > 0
_, s, vt = np.linalg.svd(x, full_matrices=False)
code = x @ vt[:1].T
fraction = s[0]**2 / (s**2).sum()
print(fraction, code.ravel())
assert fraction > .999
np.testing.assert_allclose(code[label], code[~label], atol=1e-12)
assert np.all(x[label, 1] > x[~label, 1])
```

The largest direction captures more than 99.9 percent of the variance. Every retained code occurs with both labels. Perfect reconstruction of most variation and perfect class separation are different objectives. If the compressed representation feeds a classifier, evaluate its predictions alongside reconstruction error.

## Account for the decoder in a storage claim

A team proposes storing 64-coordinate images as eight-coordinate codes. Each scalar uses four bytes. Everyone shares one mean of length 64 and an eight-by-64 basis. At what smallest number of images does this representation use fewer scalar values than storing every original image?

> Include the shared mean and basis once, then compare the two totals as functions of the number of images.

### Worked solution

The original cost is `64N` values. The compressed representation uses `8N + 64 + 512 = 8N + 576`. A saving requires `56N > 576`, or more than 10.285 images. Eleven images are the first profitable integer count under these assumptions. Real files also carry metadata and may store the original pixels in fewer than four bytes. Compare actual formats before claiming an eightfold storage saving.
