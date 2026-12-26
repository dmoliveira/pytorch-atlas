# Will the same digit survive a one-pixel shift?

A digit recognizer looks excellent on centered handwriting. Someone draws a seven slightly to the right and the prediction changes. A natural question is why this can happen in a convolutional network that shares its filters across locations. The answer lies in the distinction between moving a representation and keeping a decision fixed.

A transformation is translation equivariant when shifting the input shifts the output correspondingly. A stride-one convolution on a sufficiently extended grid has this property. A classifier is translation invariant when its final prediction stays the same under the input shift. Equivariance in an early layer alone gives no guarantee about the final classifier.

The small LeNet-inspired network in the lab alternates local filters, smooth nonlinearities and average pooling before its dense layers. Strided pooling chooses a fixed spatial grid. Flattening exposes the locations on that grid to a classifier with separate coefficients. The edges of a finite image introduce another complication, because a shift can remove real pixels.

## Trace one stroke through a pooling grid

Use a six-pixel row and nonoverlapping two-pixel averages. The stroke covers two neighboring pixels. Move it one place to the right per trial without losing any ink. To make the consequence visible, compute a final score with coefficients `[2, 0, −1]` on the three pooled values.

| Shift | Raw row | Pooled row | Score |
| --- | --- | --- | --- |
| 0 | 1 1 0 0 0 0 | 1, 0, 0 | 2 |
| 1 | 0 1 1 0 0 0 | 0.5, 0.5, 0 | 1 |
| 2 | 0 0 1 1 0 0 | 0, 1, 0 | 0 |

The total ink is two in every case. After the first shift the stroke straddles a pooling boundary, reducing the peak response. After the second shift the peak returns but in a different slot. A fixed threshold of 1.5 would accept only the first image. Summing all pooled activations would remove this sensitivity here, at the cost of discarding location information.

### Quick check

Move the same two-pixel stroke into the last two positions of the six-pixel row. What score does the given classifier return?

> The pooled representation has one nonzero entry. Match it to the final coefficient.

**-1**. The pooled row is `[0, 0, 1]`. Location alone reverses the sign of the score.

## Follow the digit through the reduced architecture

The first three-by-three convolution uses padding one to preserve eight-by-eight spatial dimensions. Tanh acts independently on each response. Average pooling cuts the grid to four by four. The second convolution produces sixteen channels and another pooling step leaves two by two. Flattening gives `16 × 2 × 2 = 64` values for the first dense layer.

The training loop visits only the training indices. Evaluation uses the held-out images twice. `clean[..., :-1]` removes the last column and `pad(..., (1, 0))` inserts a zero column on the left. The recorded accuracy falls from about 0.918 to 0.411. This experiment measures the combined effect of a grid change and possible cropping. Preserve the paired sample IDs to identify which originally correct digits are lost.

## Separate pooling phase from lost ink

Build a small batch of identical strokes at successive offsets. Use a fixed averaging operation and compute both the maximum and total response. Include a control that would change if the shift removed ink.

```python
import torch
from torch.nn.functional import avg_pool1d

rows = torch.zeros(4, 1, 8)
for s in range(4):
    rows[s, 0, s:s+2] = 1
pooled = avg_pool1d(rows, kernel_size=2, stride=2)
peaks = pooled.amax(dim=(1, 2))
print(pooled[:, 0].tolist(), peaks.tolist())
torch.testing.assert_close(rows.sum((1, 2)), torch.full((4,), 2.))
torch.testing.assert_close(peaks, torch.tensor([1., .5, 1., .5]))
assert torch.equal(pooled.sum((1, 2)), torch.ones(4))
```

The peaks alternate between one and one half. Total input and output mass stay constant within their respective scales. This isolates the sampling grid as a sufficient source of variation before any learned layer is involved. Try stride one and inspect the positions of the maxima.

## Audit the augmentation claim

A shifted test set contains 450 images. A baseline loses 230 previously correct predictions after the shift but fixes 10 previous errors. An augmented model loses 80 and fixes 20. Can you conclude which model has higher shifted accuracy? Specify the missing evidence and a useful comparison.

> Express shifted correct count as clean correct count minus losses plus gains for each model.

### Worked solution

The baseline’s shifted count equals its clean count minus 220. The augmented model’s equals its clean count minus 60. You know the change for each model, but the two clean counts could differ by more than 160. Report both clean and shifted scores, paired transitions and counts of cropped foreground pixels. Compare the same split, initializations, update budget and preprocessing. Restrict augmentation to training and reserve a second shift direction for checking whether the improvement generalizes.
