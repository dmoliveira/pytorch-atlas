"""Keep softmax finite

Class scores are unbounded. Exponentiating a large positive logit can overflow, even when the final probability is ordinary. Adding a constant to every score in a row should leave the answer unchanged.

Subtracting the maximum cancels a common factor in numerator and denominator. The largest exponent becomes one. For training with integer class labels, cross entropy combines a stable log-softmax with negative log likelihood. Feed it raw scores.

Add 1000 to both scores, then compare direct exponentiation to softmax. Compute the loss if the lower score is the target.

The direct ratio becomes undefined in float32. Stable probabilities remain about 0.269 and 0.731. Target zero costs about 1.313.

What happens when both logits increase by 12?|The probabilities stay fixed|Both double|The first becomes zero

Softmax depends on score differences. A shared shift cancels algebraically.
"""

import torch
import torch.nn.functional as F

s = torch.tensor([[1000.0, 1001.0]])
stable = (s - s.amax(1, keepdim=True)).exp()
p = stable / stable.sum(1, keepdim=True)
print(p, F.cross_entropy(s, torch.tensor([0])))
torch.testing.assert_close(p, s.softmax(1))
