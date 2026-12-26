# Which scores deserve an inspection?

A machine-vision model scores parts before packaging. Inspecting a good part uses time. Shipping a defective part creates rework. A model score alone cannot decide how to trade those outcomes. The decision requires a threshold, an explicit cost for each mistake and sometimes a limit on inspection capacity.

Call an inspection a positive prediction. A false positive is a good part sent for inspection. A false negative is a defective part that escapes. Precision measures the share of inspected parts that are defective. Recall measures the share of all defective parts that are inspected. These quantities have different denominators. Drawing the four counts first makes the distinction concrete.

Suppose the score is a well-calibrated probability `p` of a defect. Assume correct decisions cost zero, a false alarm costs 2 and a miss costs 8. Inspecting incurs expected cost `2(1 − p)`. Passing a part incurs `8p`. Inspection is cheaper when `2 < 10p`. The break-even probability is 0.2. A raw ranking score has no automatic claim to that interpretation.

## Walk down the ranked queue

Five held-out parts arrive with scores 0.90, 0.70, 0.45, 0.25 and 0.10. Their defect labels in that order are 1, 0, 1, 0 and 0. Move the threshold downward. Each newly admitted part changes one of the two error counts.

| Threshold | Inspected | False alarms | Misses | Cost |
| --- | --- | --- | --- | --- |
| 0.95 | 0 | 0 | 2 | 16 |
| 0.90 | 1 | 0 | 1 | 8 |
| 0.70 | 2 | 1 | 1 | 10 |
| 0.45 | 3 | 1 | 0 | 2 |
| 0.25 | 4 | 2 | 0 | 4 |

The threshold includes ties. At 0.45, two of three inspections find a defect, giving precision `2/3` and recall `2/2`. At 0.90 precision rises to one while recall falls to one half. The lowest observed cost in this table occurs at 0.45. Five outcomes offer little evidence about the calibration assumption behind the theoretical threshold. Choose and validate the policy on separate data.

### Quick check

Keep threshold 0.70 and change the cost of a missed defect to 12. With a false alarm still costing 2, what is the total cost on the five parts?

> Read the false alarm and miss counts from the same row. The scores do not change.

**14** cost units. The policy makes one error of each type. Repricing the errors adds four units to the old cost.

## Trace the confusion matrix in the lab

The Python example uses six scores and a different cost ratio. `labels=[0, 1]` fixes the ordering even when one class has no predictions. Rows represent truth and columns represent decisions. Flattening the matrix produces true negatives, false positives, false negatives and true positives in that order.

At threshold 0.5, scores 0.6, 0.7 and 0.9 enter the queue. The first is a false alarm. The defect scored 0.31 is missed. With the lab’s costs the total is six. If you extend the sweep past the largest score, the queue is empty and precision has denominator zero. Decide how to report an undefined value and always show the queue size.

## Discover how ties affect capacity

A supervisor can inspect at most two parts. Several parts have exactly the same score after rounding. Enumerate every distinct queue achievable using a single inclusive threshold.

```python
import numpy as np

scores = np.array([.9, .7, .7, .7, .1])
thresholds = [np.inf, *np.unique(scores)[::-1]]
sizes = [int((scores >= t).sum()) for t in thresholds]
print(sizes)
assert sizes == [0, 1, 4, 5]
order = np.argsort(-scores, kind="stable")
assert order[:2].tolist() == [0, 1]
```

The queue jumps from one item to four. A stable ordering can fill exactly two places, but the second item now depends on input order. A production system should document its tie policy. If arrival order systematically favors one supplier, evaluate that effect and consider a reproducible rotation among tied items.

## Choose a policy when inspection has its own cost

Every inspection now takes 1 unit of labor even when the part is defective. This cost is additional to the earlier false-alarm cost of 2. A missed defect still costs 8. Derive the new break-even probability for a calibrated model without a capacity constraint. Explain the change.

> Add the labor term to the expected cost of every inspection. Keep the cost of passing unchanged.

### Worked solution

Inspecting costs `1 + 2(1 − p) = 3 − 2p` in expectation. Passing costs `8p`. The two match at `3 = 10p`, giving 0.3. The extra labor raises the amount of evidence required to justify inspection. Under a hard capacity limit, rank eligible parts by expected savings and stop when capacity is exhausted or the next saving is nonpositive.
