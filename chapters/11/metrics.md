# What does a global score count?

A model is evaluated on two data shards. The first machine processes a handful of clean examples. The second handles most of the real traffic. Both return a percentage. Averaging the percentages gives the machines equal influence. That may describe the average site, but a customer chosen uniformly from all requests has a very different chance of landing on each site.

Before communicating a metric, identify its numerator and denominator. Accuracy is correct decisions divided by valid examples. Mean absolute error is total absolute error divided by valid observations. For a mean token loss the denominator might be the number of unmasked targets. Summing the necessary counts first preserves the correct weighting across arbitrary partitions.

Some metrics require more information. A confusion matrix can be added entry by entry before deriving precision, recall and F1. A ranking statistic that compares scores across examples can need cross-shard ordering information. A compact local summary is useful only if it retains enough information for the global calculation.

## Reconstruct a classification report

Two sites report defect detections. Use `precision = TP / (TP + FP)`, `recall = TP / (TP + FN)` and `F1 = 2TP / (2TP + FP + FN)`. Keep the integer counts until the end.

| Site | True positives | False positives | Misses | Local F1 |
| --- | --- | --- | --- | --- |
| A | 2 | 0 | 0 | 1.000 |
| B | 8 | 8 | 4 | 0.571 |
| Combined | 10 | 8 | 4 | 0.625 |

The average of the two local F1 values is about 0.786. For the combined population, precision is `10 / 18` and recall is `10 / 14`. The pooled F1 is `20 / 32 = 0.625`. Averaging local F1 by the number of examples is also generally insufficient because each local denominator depends on the pattern of errors.

### Quick check

Suppose site B corrects four false alarms without changing the number of hits or misses. What is the new combined F1, rounded to three decimal places?

> Reduce the combined false positive count to four and recompute the fraction from the counts.

**0.714**. The new fraction is `20 / (20 + 4 + 4) = 20 / 28`. Rounding the final score preserves the full accuracy of the intermediate counts.

## Inspect the lab’s reduction boundary

The local simulation starts with two rows, `[2, 2]` and `[40, 100]`. Each row stores correct and total counts. The two local accuracies are 1 and 0.4. Their arithmetic average is 0.7. Summing the rows gives 42 correct among 102 observations, about 0.4118.

`aggregate` clones its input before an optional in-place `all_reduce`. With no active process group the program passes the pre-summed count pair. In a distributed evaluation, each rank should pass its own local pair to the collective. If every rank passes an already global pair, the ratio might still look right while both counts are multiplied by world size. Check the total against the dataset manifest.

## Give a rank no positive examples

Construct a partition on which local recall would divide by zero. Compare the correct global calculation with one that silently replaces an undefined local recall by zero before averaging.

```python
import torch

# Columns hold true positives and false negatives.
counts = torch.tensor([[0, 0], [3, 1], [1, 1]])
positives = counts.sum(1)
local_zero_fill = counts[:, 0] / positives.clamp_min(1)
global_recall = counts[:, 0].sum() / positives.sum()
print(local_zero_fill.tolist(), global_recall.item())
torch.testing.assert_close(global_recall, torch.tensor(4 / 6))
assert not torch.isclose(local_zero_fill.mean(), global_recall)
```

The empty-positive shard contributes zero to both pooled counts. The combined recall is four sixths. Zero-filling and averaging gives about 0.417. For a global dataset containing no positive examples, recall remains undefined. Publish the convention and the supporting counts instead of relying on a hidden denominator adjustment.

## Determine whether local AUCs are enough

One worker has a positive scored 0.9 and a negative scored 0.8. Another has a positive scored 0.2 and a negative scored 0.1. Each local area under the ROC curve is one. Compute the global AUC by counting how often a positive outranks a negative. Explain the information lost by returning only two local AUCs.

> Form all four positive-negative comparisons, including pairs from different workers.

### Worked solution

The 0.9 positive beats both negatives. The 0.2 positive beats only the 0.1 negative. Three of four comparisons succeed, so global AUC is 0.75. Local reports omit the cross-worker comparison in which 0.2 loses to 0.8. For a small evaluation gather valid scores and labels, deduplicate any sampler padding and compute a global reference. For larger workloads, a shared histogram can approximate the ordering if its binning error is also evaluated.
