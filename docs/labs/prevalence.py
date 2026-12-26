"""How many alerts will be useful?

An automated factory flags 90 percent of faulty parts and mistakenly flags 2 percent of good parts. These rates are conditional on the true state. A technician reading an alert needs the inverse conditional probability. How often is a flagged part actually faulty?

Hold both conditional rates fixed and vary the fault fraction. Compute expected counts before dividing. As failures become rare, false alerts from the large pool of good parts can dominate. Recall stays constant here by design. If the input distribution changes within each class, the conditional rates may change too.

At a 1 percent fault rate in a batch of 10,000 parts, how many true and false alerts do you expect?

There are 100 faulty and 9,900 good parts. Expect 90 true alerts and 198 false alerts, so 90 out of 288 alerts, or 31.25%, refer to real faults.

Solve for the largest false-positive rate that still permits precision of at least 50 percent at the 1 percent fault rate.

Expected true alerts are 90. False alerts must be at most 90 among 9,900 good parts. The false-positive rate must therefore be at most 90/9900, or about 0.91 percent. Check whether reducing it costs recall on a validation set.

Which denominator gives precision?|All flagged parts|All faulty parts|All good parts

Precision conditions on an alert. Recall conditions on a true fault. Exchanging the two questions changes the denominator.

Saito & Rehmsmeier · Precision and recall for imbalanced datasets (2015)|https://doi.org/10.1371/journal.pone.0118432
"""

import numpy as np

n = 10000
tpr, fpr = 0.9, 0.02
for fraction in (0.5, 0.1, 0.01, 0.001):
    faults = n * fraction
    tp, fp = tpr * faults, fpr * (n - faults)
    precision = tp / (tp + fp)
    recall = tp / faults
    print(
        f"faults {fraction:6.1%}   TP {tp:4.0f}   FP {fp:6.1f}   precision {precision:.1%}   recall {recall:.1%}"
    )
    np.testing.assert_allclose(
        precision, tpr * fraction / (tpr * fraction + fpr * (1 - fraction))
    )
