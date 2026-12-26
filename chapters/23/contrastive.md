# Which transformations should an embedding ignore?

Take a photograph of a bicycle. Make two views using different crops and changes in brightness. A contrastive learner can treat these views as a positive pair and ask each to find the other among distractors. This creates a training signal from how the data were generated, even without a human-provided bicycle label.

The representation will be encouraged to keep information that helps match positive views and discard some information that varies between them. The augmentation policy therefore encodes assumptions. If the downstream task needs color, aggressively changing it can remove useful evidence. A crop that removes the object entirely can turn a presumed positive pair into a misleading example.

With two views of each of N source examples, a batch contains `2N` embeddings. Normalize each row, compute pairwise dot products and divide by a temperature. For each anchor, remove its own similarity and use its other view as the target. The denominator contains one partner and `2N − 2` distractors. This is a classification problem in which the candidate identities come from the batch.

## Work out the loss of one anchor

Suppose a batch contains two sources A and B with two views each. For anchor A₁ the unscaled cosine similarities are one to itself, 0.8 to its partner and 0.2 to each view of B. Use temperature 0.5 and subtract the largest permitted score before exponentiation.

| Candidate | Scaled score | Relative weight | Role |
| --- | --- | --- | --- |
| A₁ | 2.0 | 0 | Masked self |
| A₂ | 1.6 | 1 | Positive |
| B₁ | 0.4 | 0.301 | Distractor |
| B₂ | 0.4 | 0.301 | Distractor |

The partner probability is `1 / (1 + 2 exp(−1.2))`, about 0.624. The loss is about 0.472 nats. If all embeddings collapse to the same direction, the three allowed similarities tie. The partner probability becomes one third. Lowering the temperature cannot break a tie between identical scores.

### Quick check

A batch contains five original examples and two views per example. Under complete collapse, what is the probability assigned to the correct partner for one anchor? Round to three decimals.

> Remove only the anchor itself from the ten available embeddings.

**0.111**. Nine candidates remain, including the partner. Equal similarities give equal mass to each candidate.

## Trace the partner indices in the program

The lab stacks four perturbed basis vectors followed by a second set in the same source order. Adding four and taking the remainder modulo eight maps each index to its partner in the other half. Normalization removes the vector lengths before the similarity matrix is formed. A Boolean identity matrix marks only the self comparisons for exclusion.

The smallest tested temperature produces a very small loss because the partners in this constructed dataset are already close. Increasing temperature distributes more probability among distractors. This demonstrates the effect of the scoring rule on fixed vectors. Choosing a training temperature for a different dataset requires evaluating the representations learned under each setting.

The final test uses eight identical vectors. Each row has seven legal candidates and loss `log(7)`, about 1.946. This baseline can detect errors in the mask or denominator independently of training quality.

## Catch a shuffle that keeps the wrong partners

Rearrange two complete view blocks into adjacent pairs. Compare the original half-batch offset with the correct pairing under the new layout. Use exact copies so the target mismatch is easy to diagnose.

```python
import torch
from torch.nn.functional import cross_entropy

z = torch.eye(3).repeat_interleave(2, dim=0)
idx = torch.arange(6)
scores = (z @ z.T / .1).masked_fill(torch.eye(6, dtype=torch.bool), -torch.inf)
correct = idx ^ 1
wrong = (idx + 3) % 6
loss = cross_entropy(scores, correct)
mismatch = cross_entropy(scores, wrong)
print(correct.tolist(), loss.item(), mismatch.item())
assert (correct[correct] == idx).all()
assert loss < .001 and mismatch > 9
```

Flipping the lowest bit exchanges 0 with 1, 2 with 3 and 4 with 5. The obsolete rule pairs unrelated rows. A high loss can therefore arise from a labeling bug even with perfectly matching embeddings. Retain source IDs and check the partner mapping after shuffling or gathering views across devices.

## Defend a batch with several positives

A batch contains three crops of each underlying photograph. The single-partner objective would treat one true sibling as a distractor. Design an objective that gives credit for recovering either sibling and describe one limitation.

> Sum the probability mass over all valid siblings. Keep the anchor itself out of the denominator.

### Worked solution

For each anchor, form the log-sum-exp of all allowed scores and subtract the log-sum-exp over its two siblings. This is the negative logarithm of the total probability assigned to a correct match. A model can make the loss small by matching only the easiest crop. If every sibling should be close, compare an objective that averages individual negative log probabilities across the positive set. Evaluate performance on the transformations the final application must tolerate.
