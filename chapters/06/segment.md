# Can a model miss every object and still score highly?

A camera looks for small paint defects on a large panel. Nearly every pixel belongs to the clean surface. Predicting background everywhere would classify those pixels correctly. A high fraction of correct pixels could therefore describe a system that never locates a defect.

In semantic segmentation each pixel receives a class. For one foreground class, draw the set of pixels marked by the reference and the set marked by the model. Their intersection contains the correctly localized foreground. Their union contains every pixel that either side calls foreground. Intersection over union, IoU, divides the first area by the second. Correct background pixels disappear from this ratio.

Use three counts to explain the score. True positives occupy both sets. False positives occupy only the prediction. False negatives occupy only the reference. Then `IoU = TP / (TP + FP + FN)`. False detections and missed pixels both enlarge the denominator. The formula leaves one convention to define separately when both masks are empty.

## Shift an object without changing its area

A ten-by-ten image contains a two-by-three rectangular defect. Predict a rectangle of the same shape one column to the right, fully within the frame. The true and predicted rectangles share two columns and two rows. Compare the shift with two other proposals.

| Prediction | TP | FP | FN | Accuracy | IoU |
| --- | --- | --- | --- | --- | --- |
| Exact | 6 | 0 | 0 | 1.00 | 1.00 |
| Shifted | 4 | 2 | 2 | 0.96 | 0.50 |
| Empty | 0 | 0 | 6 | 0.94 | 0.00 |

The shift changes four pixels out of a hundred. Yet the overlap is only four out of eight foreground locations in the union. The empty prediction has even fewer correct foreground pixels, while its accuracy is only two percentage points lower. Enlarging the background around all three masks would raise both imperfect accuracy values without changing either IoU.

A related measure is the Dice coefficient, `2TP / (2TP + FP + FN)`. The shifted rectangle gets `8 / 12`, about 0.667. For a single nonempty union the relation is `Dice = 2 × IoU / (1 + IoU)`. Convert each case before averaging if you need mean Dice.

### Quick check

Predict only the left half of a four-by-four foreground square with no extra pixels. What is the foreground IoU?

> Eight pixels are found. The union still includes all sixteen reference pixels.

**0.5**. With no false positives the union equals the reference area. In this special case IoU equals foreground recall.

## Read the mask operations as set arithmetic

The baseline creates an eight-by-eight Boolean array. Slices `2:4` include indices 2 and 3. Applying the slice to both axes produces a four-pixel square. Rolling one column leaves two pixels in common and six pixels in the union. `&` implements intersection, `|` implements union and summing the Boolean array counts true positions.

Both the shifted and empty predictions get 60 pixels correct out of 64. Their IoUs are one third and zero. The conditional assigns one when both masks are empty. Publish that convention if empty images occur often. Also remember that `roll` wraps values across a border. Use explicit padding and cropping to simulate a physical translation near the edge.

## Change only the averaging rule

A validation set contains one large object and one tiny object. The model gets the large object exactly right and entirely misses the small one. Compare equal-image averaging with pooling the counts first.

```python
import torch

truth = torch.zeros(2, 10, 10, dtype=torch.bool)
truth[0, :9] = True
truth[1, 0, 0] = True
pred = truth.clone()
pred[1] = False
hits = (truth & pred).sum((1, 2))
areas = (truth | pred).sum((1, 2))
macro = (hits / areas).mean()
pooled = hits.sum() / areas.sum()
print(macro.item(), pooled.item())
assert macro == 0.5 and pooled > 0.98
```

The first image contributes 90 overlapping pixels. The second contributes one missed pixel. Pooling gives `90 / 91`, while the per-image average gives equal influence to scores one and zero. If tiny defects are important, report a size breakdown and object-level detection rate beside the overlap statistic.

## Choose an empty-mask convention

A dataset has 80 empty panels and 20 panels with one defect each. A model always predicts empty. Compute mean IoU when matching empty masks score one, then compute mean IoU restricted to panels that contain a true defect. Explain what additional rate would make the report informative.

> Split the evaluation into a clean-panel decision and a localization problem on defective panels.

### Worked solution

The first convention gives `(80 × 1 + 20 × 0) / 100 = 0.8`. The defective-panel mean is zero. The clean-panel false alarm rate is also zero, while the fraction of defective panels with a detected object is zero. Reporting both rates makes the behavior explicit. Specify a minimum overlap for calling an object detected and keep its definition fixed when comparing systems.
