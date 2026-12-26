"""Compress handwritten digits with SVD

Treat each 8 by 8 digit as a vector of 64 brightness values. Center the training rows and factor them into left singular vectors, singular values and right singular vectors. The leading right singular vectors are orthogonal directions along which the centered training points vary most.

Encode a new image by projecting it onto the first k directions. Decode by projecting back and adding the training mean. Compare the fraction of training variance retained with reconstruction error on unseen digits. A good compressor may still discard small strokes that distinguish two labels.

What would a decoder with zero retained directions show for every image?

The training mean image. The projection has no columns, so the projected-back contribution is zero and only the mean is added.

Negate one row of the basis before both encoding and decoding. What changes about the reconstruction?

That coordinate in the code changes sign. Multiplying by the negated direction flips it back, leaving the same reconstruction. This is why two correct SVD routines can disagree on individual vector signs.

Which quantity is proportional to variance along one principal axis?|The squared singular value|The sum of that vector’s entries|The original digit label

The projected training column equals a unit left singular vector scaled by its singular value. Squaring and summing gives that value squared.

scikit-learn · Principal component analysis|https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
"""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

x, test = train_test_split(load_digits().data / 16, test_size=0.25, random_state=8)
mu = x.mean(0)
_, s, basis = np.linalg.svd(x - mu, full_matrices=False)
previous = np.inf
for k in (0, 2, 8, 24, 64):
    code = (test - mu) @ basis[:k].T
    decoded = mu + code @ basis[:k]
    mse = np.mean((test - decoded) ** 2)
    fraction = (s[:k] ** 2).sum() / (s**2).sum()
    print(f"k={k:2d}   variance={fraction:.3f}   held-out MSE={mse:.5f}")
    assert mse <= previous + 1e-12
    previous = mse
np.testing.assert_allclose(decoded, test, atol=1e-12)
