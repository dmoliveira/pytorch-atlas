# Which pixels receive a calibration value?

Imagine correcting a color cast in a batch of photographs. The calibration file gives three offsets, one for red, one for green and one for blue. An image tensor might have millions of entries. The useful information in the offsets is still only three numbers. To reuse them correctly, write down which pixel coordinates should change the choice of offset.

Call the image axes batch, channel, height and width, in that order. The desired result is `corrected[b, c, h, w] = image[b, c, h, w] − offset[c]`. Notice that the rightmost term depends only on `c`. Translate this fact into a shape by writing a singleton, a dimension of size one, for each index you want to ignore.

PyTorch compares shapes from the right. Imagine filling missing leading axes with ones. In each position the sizes must match or one must be 1. Along an expanded axis the same input position supplies every required value. This is broadcasting. It avoids an explicit repeated input tensor, though the result of the subtraction still needs room for every output element.

## Audit a calibration on a tiny image

Take a single image with three channels, two rows and four columns. Prepare offsets `[2, 5, 9]`. Compare two layouts before doing any arithmetic.

| Quantity | Batch | Channel | Height | Width |
| --- | --- | --- | --- | --- |
| Image | 1 | 3 | 2 | 4 |
| Raw vector, aligned | 1 | 1 | 1 | 3 |
| Reshaped offsets | 1 | 3 | 1 | 1 |

The raw vector meets width 4 with size 3. This fails early, which is useful. The reshaped version matches the channel dimension and reuses each entry over eight positions. Suppose one pixel reads `[41, 52, 63]`. After subtracting offsets its values are `[39, 47, 54]`. In the same image, every other blue reading also decreases by 9.

Change the file format to channels last, `[batch, height, width, channel]`. Now a length-three vector aligns directly. Carrying the earlier reshape into this new pipeline could introduce a mismatch. Name the layout in any function that accepts images from another library.

### Quick check

A new batch contains five images of height 6 and width 8. How many entries receive the green calibration offset?

> Hold the channel fixed, then count the choices of image, row and column.

**240** entries. Each of the five images has 48 green values. Multiplying by three again would count all channels.

## Locate the axes in the lab

The program deliberately fills `x` with ones so that a color difference can only come from the correction. Read `means.view(1, 3, 1, 1)` as four instructions. Reuse across photographs, select by channel, reuse down rows and reuse across columns. Each offset reaches `2 × 4 × 5` entries.

The expression `out[0, :, 0, 0]` freezes all indices except channel. It exposes the three corrected intensities for a single pixel. Comparing with `1 - means` checks that the expected channel differences appear there. To guard against a spatially varying mistake, sample a distant pixel too, or check an identity over the complete difference tensor.

## Find a silent error in a square batch

The same trap appears in regression. A model returns one value per example as a column, while targets arrive as a vector. Predict the shapes of the two errors below. What would a single-example test miss?

```python
import torch

pred = torch.tensor([[2.], [7.], [8.]])
target = torch.tensor([2., 7., 8.])
pairwise = pred - target
paired = pred - target[:, None]
print(pairwise, paired.square().mean().item())
assert pairwise.shape == (3, 3)
assert pairwise.square().sum().item() == 124
assert paired.shape == (3, 1) and paired.count_nonzero().item() == 0
```

The first subtraction produces all nine pairwise differences. The first row is `[0, −5, −6]`. The sum of squared differences is twice `25 + 36 + 1`, even though every prediction matches its own target. Adding a trailing axis gives three paired errors and a mean square of zero. With one example both paths produce a one-by-one array, so include a batch with several distinct labels in the test.

## Mask an irregular sequence

A speech encoder produces `[batch, time, feature] = [2, 4, 3]`. The first recording has four valid frames and the second has only two. A mask of shape `[2, 4]` contains ones for valid frames. Design an average over time for each recording and feature. Explain the denominator and handle a possible empty recording.

> Align the mask with the axes it describes. Count valid frames before dividing.

### Worked solution

Use `m = mask.unsqueeze(-1)` to get `[2, 4, 1]`. Assuming finite padding, `(x * m).sum(1)` has shape `[2, 3]`. Divide by `m.sum(1).clamp_min(1)`, a `[2, 1]` column holding 4 and 2. The singleton broadcasts each count across three features. Dividing both rows by four would halve the second recording’s valid mean. For empty rows, report a validity flag alongside the zero result and exclude them from downstream averages. If padding contains NaNs, replace invalid entries with zero using `where` before summing because multiplication by zero leaves a NaN unchanged.
