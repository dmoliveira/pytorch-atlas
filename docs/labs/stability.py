"""Keep softmax finite

Class scores are unbounded. Exponentiating a large positive logit can overflow, even when the final probability is ordinary. Adding a constant to every score in a row should leave the answer unchanged.

Subtracting the maximum cancels a common factor in numerator and denominator. The largest exponent becomes one. For training with integer class labels, cross entropy combines a stable log-softmax with negative log likelihood. Feed it raw scores.

After subtracting the maximum of [1000, 1001], what is the probability of class 0? Estimate its cross-entropy.

The shifted scores are −1 and 0. The first probability is 1 / (1 + e), about 0.269. Its negative natural logarithm is about 1.313. Neither exponential needs a large positive argument.

Add 1000 to both scores, then compare direct exponentiation to softmax. Compute the loss if the lower score is the target.

The direct ratio becomes undefined in float32. Stable probabilities remain about 0.269 and 0.731. Target zero costs about 1.313.

What happens when both logits increase by 12?|The probabilities stay fixed|Both double|The first becomes zero

Softmax depends on score differences. A shared shift cancels algebraically.

PyTorch · Log-softmax and numerical stability|https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.log_softmax.html
"""

import torch
import torch.nn.functional as F

s = torch.tensor([[1000.0, 1001.0]])
stable = (s - s.amax(1, keepdim=True)).exp()
p = stable / stable.sum(1, keepdim=True)
print(p, F.cross_entropy(s, torch.tensor([0])))
torch.testing.assert_close(p, s.softmax(1))
