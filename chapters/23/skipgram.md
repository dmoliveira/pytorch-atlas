# Where does a word vector get its meaning?

Imagine receiving short text windows with the center word blanked out. A context containing “orbit” and “sky” suggests a different collection of centers from one containing “beat” and “sound.” Skip-gram training turns this observation around. Given a center word, learn scores that distinguish observed nearby words from examples drawn by a noise process.

Use two embedding tables. The first assigns a vector to a center word and the second assigns a vector to a context word. Their dot product is a logit for the pair. A positive training example asks the score to rise. A sampled negative asks it to fall. Sharing vectors across many pairs encourages words with similar training evidence to acquire compatible patterns of scores.

The negative-sampling distribution is part of the task. A sampled pair can be rare, implausible or even a true pair that happened to be drawn as noise. These labels describe the sampling process. Their meaning differs from an independently verified statement that two words are unrelated. The resulting sigmoid should therefore be interpreted in the context of how positives and negatives were generated.

## Balance positive and negative instructions

Suppose a single center-context pair appears three times as a positive and once as a sampled negative. For a freely adjustable scalar score s, let `p = sigmoid(s)`. Its total binary negative log likelihood is `−3 log p − log(1 − p)`. The derivative with respect to s is `4p − 3`.

| Score | Pair probability | Derivative | Descent direction |
| --- | --- | --- | --- |
| 0 | 0.50 | −1 | Increase |
| log 3 | 0.75 | 0 | Stationary |
| log 9 | 0.90 | 0.6 | Decrease |

The optimum is `log(3)`. A competing negative instruction keeps the score finite for this isolated pair. If all four observations were positive, increasing the score would continue to reduce its unregularized loss. With shared embeddings, several scores change on every update, so these independent optima may be impossible to satisfy simultaneously.

### Quick check

A different pair appears twice as a positive and six times as a negative. What sigmoid probability minimizes its isolated loss?

> Equate the predicted positive count over eight observations with the two observed positives.

**0.25**. The corresponding score is negative, `log(1/3)`. A word pair can occur in real text and still receive a negative score under a particular sampling scheme.

## Decode the sampling expression in the lab

The first two context IDs refer to beat and sound. The last two refer to orbit and sky. Integer division by two turns the positive context ID into its group number. Subtracting from one switches groups, multiplying by two returns the first ID of that group and a random zero or one chooses a member.

This deliberately easy sampler never draws a negative from the positive context’s group. The loss combines `logsigmoid(positive)` and `logsigmoid(-negative)`. Minimizing their negative sum pushes observed and sampled scores in opposite directions. The recorded drum row scores beat around 7.1 and orbit around −6.1.

The bass-sound pair can also receive a positive score without appearing explicitly among the six observations. Shared parameters allow generalization across the toy groups. The sampler itself encodes much of their structure, so these scores offer limited evidence about semantic learning in real text.

## Change the number of negatives for one pair

Fit one scalar score analytically through the observed counts, then verify its derivative with PyTorch. Increase only the number of negative samples and track the change in log odds.

```python
import math
import torch
from torch.nn.functional import logsigmoid

scores = []
for negatives in (1, 3, 9):
    s = torch.tensor(math.log(3 / negatives), dtype=torch.float64, requires_grad=True)
    loss = -3 * logsigmoid(s) - negatives * logsigmoid(-s)
    loss.backward()
    scores.append(s.item())
    assert abs(s.grad.item()) < 1e-12
print(scores)
assert scores[0] > scores[1] == 0 > scores[2]
```

The fitted logit falls from about 1.099 through zero to −1.099. The number of positive co-occurrences stayed fixed. Comparing raw embedding dot products across training runs with different negative sampling rates requires care, especially if a downstream application applies one absolute threshold.

## Design a tougher evaluation

A student trains on the four context words and reports perfect discrimination between the two hand-built groups. Propose a test that asks whether the embeddings distinguish individual contexts inside each group. Specify how to avoid an impossible evaluation.

> List the positive contexts for each center before choosing a competing candidate. A useful competitor should differ from the known relevant answers.

### Worked solution

Collect independent text windows or judged associations that distinguish contexts within each theme. Hold out complete source passages before creating training pairs. For each test center rank plausible same-theme alternatives alongside unrelated items, allowing several correct answers where appropriate. Report separate scores for easy cross-theme pairs and difficult within-theme pairs. The supplied four-word example alone contains centers with both same-theme contexts labeled positive, so declaring one of those contexts incorrect would manufacture a contradiction.
