"""Score a segmentation mask

In semantic segmentation each pixel gets a class. A model that predicts only background may have impressive pixel accuracy on a nearly empty image. Compute intersection over union to focus on the region of interest.

Count pixels in both masks and divide by pixels in either. A one-pixel shift matters more for small objects. Decide how to handle two empty masks before aggregating results and disclose whether large images dominate the score.

The square contains four foreground pixels. Shift it one column. What are the intersection, union and number of correct pixels?

The squares share one column of two pixels. The union has 4 + 4 − 2 = 6 pixels, so IoU is 2/6. Four pixels change status. The remaining 60 of 64 are correct, the same accuracy as predicting only background.

Shift a two-by-two square one column. Work out IoU and accuracy for the eight-by-eight image. Compare with predicting empty.

The shifted overlap is two pixels and the union is six. IoU is 1/3 and accuracy is 60/64. Empty predictions also score 60/64 accuracy but zero IoU.

What is the denominator in IoU?|Size of the union|All pixels|Size of the intersection

The union counts all locations claimed by the reference, prediction or both, once each.

scikit-learn · Jaccard overlap score|https://scikit-learn.org/stable/modules/generated/sklearn.metrics.jaccard_score.html
"""

import torch

target = torch.zeros(8, 8, dtype=torch.bool)
target[2:4, 2:4] = True
for p in (target.roll(1, 1), torch.zeros_like(target)):
    union = (target | p).sum()
    iou = (target & p).sum() / union if union else torch.tensor(1.0)
    print((p == target).float().mean().item(), iou.item())
