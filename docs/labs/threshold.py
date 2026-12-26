"""Price a false alarm

An inspection model returns a score per part. A threshold turns each score into a decision. Precision asks how many flagged parts were defective. Recall asks how many defective parts were flagged.

Lowering a threshold may catch more defects and create more inspections. Assign each missed defect a cost of five and each unnecessary inspection a cost of one. Tune on validation scores and lock the rule before evaluating fresh parts.

At threshold 0.5, count false alarms and missed defects. What is the cost if a miss costs five times as much?

The scores 0.6, 0.7 and 0.9 are flagged. The first is a false alarm and the positive example at 0.31 is missed. Cost is 1 + 5 = 6, even though two of the three alerts are correct.

Calculate the cost at thresholds 0.3, 0.5 and 0.8. Which of the three would you ship under these costs?

At 0.3 there are two false alarms and no misses, cost 2. At 0.5 one false alarm and one miss cost 6. At 0.8 two misses cost 10. Use 0.3 on this validation sample.

If a missed defect becomes much more expensive, which direction tends to help?|Lower the threshold|Raise the threshold|Discard all positive predictions

A lower cutoff includes more cases and cannot reduce recall on a fixed scored sample.

scikit-learn · Tuning the decision threshold|https://scikit-learn.org/stable/modules/classification_threshold.html
"""

import numpy as np
from sklearn.metrics import confusion_matrix

scores = np.array([0.1, 0.31, 0.4, 0.6, 0.7, 0.9])
truth = [0, 1, 0, 0, 1, 1]
for t in (0.3, 0.5, 0.8):
    tn, fp, fn, tp = confusion_matrix(truth, scores >= t, labels=[0, 1]).ravel()
    print(t, "cost", fp + 5 * fn, "precision", tp / (tp + fp), "recall", tp / (tp + fn))
