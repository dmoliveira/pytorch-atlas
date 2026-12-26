# How do sixteen pixels become one transformer token?

A transformer accepts a sequence of vectors. An image arrives as a grid with channels, rows and columns. A vision transformer can divide the grid into nonoverlapping rectangles and project each rectangle into a vector of fixed width. The resulting sequence can enter an attention block much like a sequence of text embeddings.

A square patch of side P in a C-channel image contains `CP²` scalar values. Flatten those values in a consistent order and multiply by a learned projection. Reuse the same projection at every location. That operation is equivalent to a convolution whose kernel size and stride both equal P, provided channel order, weights, bias and padding agree.

Order still needs attention. The vector for a patch describes its contents. A position vector can indicate where it came from. A separate learned classification token gives the encoder a designated position at which to aggregate information from the patches. Its output can then feed a prediction head.

## Tokenize a four-by-four grayscale image

Write the integers 0 through 15 in row-major order on a four-by-four grid. Divide the image into four two-by-two patches. Use two output features per patch. The first sums its entries and the second subtracts the left column sum from the right column sum.

| Patch | Flattened entries | Sum | Right minus left |
| --- | --- | --- | --- |
| Upper left | 0, 1, 4, 5 | 10 | 2 |
| Upper right | 2, 3, 6, 7 | 18 | 2 |
| Lower left | 8, 9, 12, 13 | 42 | 2 |
| Lower right | 10, 11, 14, 15 | 50 | 2 |

The first projection row is `[1, 1, 1, 1]` and the second is `[−1, 1, −1, 1]`. A simple reshape of the contiguous image into four consecutive groups of four would instead make each image row a token. The numerical shape would be correct while every patch contained the wrong neighborhood.

### Quick check

Keep the same four patches and add one classification token. How many entries are in one head’s full square attention score matrix for this image?

> Include the classification token as both a query and a key.

**25**. Five queries each compare with five keys. The patch projection width controls the length of a dot product, while token count controls the number of pairs.

## Prove the two implementations agree in the lab

The input has two RGB images of side eight. Each four-by-four patch contains 48 numbers. A stride-four convolution produces twelve channels on a two-by-two grid. Flattening the spatial axes and transposing gives shape `[2, 4, 12]`. The explicit `unfold` version first exposes `[2, 4, 48]` and applies the flattened convolution weights with `linear`.

The equality test checks both the arrangement of the pixels and the shared parameters. Next, `cls.expand` gives each image the same trainable starting vector. Concatenation adds a fifth position and the position table has matching length. The three-head encoder transforms this sequence and the program reads position zero, giving one width-twelve representation per image. The weights are untrained, so this test establishes the tensor pipeline.

## Expose a patch-order bug with a numbered grid

Compare the explicit neighborhood extraction with the tempting direct reshape. Apply the two fixed projections from the worked example and verify their outputs using a convolution.

```python
import torch
from torch.nn import functional as F

image = torch.arange(16.).reshape(1, 1, 4, 4)
patch = F.unfold(image, 2, stride=2).transpose(1, 2)
wrong = image.reshape(1, 4, 4)
w = torch.tensor([[1., 1., 1., 1.], [-1., 1., -1., 1.]])
tokens = patch @ w.T
conv = F.conv2d(image, w.reshape(2, 1, 2, 2), stride=2)
print(tokens.tolist())
assert patch.shape == wrong.shape and not torch.equal(patch, wrong)
torch.testing.assert_close(tokens, conv.flatten(2).transpose(1, 2))
assert tokens[0, :, 0].tolist() == [10., 18., 42., 50.]
```

Numbering every pixel makes it easy to locate a misplaced value. Once the order is correct, compare on a batch with several channels and nonzero biases. A grayscale identity alone cannot detect a red-blue channel swap.

## Choose a patch size for a larger input

A 224-by-224 RGB image uses 16-by-16 patches and one classification token. A teammate proposes eight-by-eight patches with the same model width. Compute the two sequence lengths and the number of attention score entries per head. How does the size of each projection row change?

> Halving the side doubles the number of patches along both axes. Square the full sequence length only after adding the extra token.

### Worked solution

The first sequence has `14² + 1 = 197` positions and 38,809 score entries. The second has `28² + 1 = 785` positions and 616,225 entries. The explicit score grid grows by nearly sixteen times. Each projection row shrinks from `3 × 16² = 768` weights to `3 × 8² = 192`. Finer tokenization can preserve smaller visual details while shifting substantially more work into the encoder. Benchmark the complete model at the intended resolution.
