# Why can a confident classifier produce an infinite loss?

A classifier assigns one real score to every possible label. These scores, called logits, can be negative or very large. They describe relative preference. Turning them into probabilities requires a positive weight for each class and a total of one. Softmax exponentiates the scores and divides each weight by the sum of all weights.

Exponentiation gives a useful interpretation. If class A leads class B by one logit, the ratio of their probabilities is `exp(1)`, about 2.72, regardless of the other classes. Raising every score by the same amount preserves all these ratios. In a computer, though, evaluating the exponentials separately can exceed the range of the number format. Dividing one overflowed value by another can then produce an undefined result.

Factor out a common scale first. If `m` is the largest logit, divide the numerator and denominator by `exp(m)` symbolically. The remaining weights are `exp(score − m)`. For finite inputs the largest is one, every other weight is at most one and the denominator includes at least that one. The algebra preserves the probabilities while making the intermediate numbers manageable.

## Normalize three scores by hand

A sorting robot sees scores 102, 101 and 100 for its three bins. Work with the gaps to the best score. Four decimal places are sufficient to estimate the probabilities.

| Bin | Logit | Shifted | Weight | Probability |
| --- | --- | --- | --- | --- |
| A | 102 | 0 | 1.0000 | 0.6652 |
| B | 101 | −1 | 0.3679 | 0.2447 |
| C | 100 | −2 | 0.1353 | 0.0900 |

The denominator is about 1.5032. If the true bin is B, cross-entropy for this single example is the negative natural logarithm of 0.2447, about 1.408. The loss would fall to about 0.408 for A and rise to 2.408 for C. The differences in losses are exactly the corresponding gaps between logits before rounding.

There is a second numerical opportunity. Instead of computing a probability and then taking its logarithm, compute the loss as `log(sum(exp(shifted))) − shifted[target]`. Even if a very small weight rounds to zero, the shifted target score can still be available.

### Quick check

Increase all three scores by 500. How much does the exact cross-entropy for bin B change?

> Compute the three gaps to the new maximum. Compare them with the shifted column.

**0**. The gaps stay at 0, −1 and −2. The shared shift cancels out of the entire probability distribution.

## Trace the class axis in the program

The lab stores a single example as a matrix with shape `[1, 2]`. The maximum along dimension 1 is computed separately for each example. Preserving the singleton lets subtraction align the maximum with the correct row even if more examples arrive. For these two scores the shifted weights are about 0.3679 and 1.

The integer target `[0]` selects the smaller score, which gives the larger loss. `F.cross_entropy` expects the original logits for this classification setup and internally handles the log normalization. Passing `p` there would treat already normalized probabilities as a fresh pair of logits and alter both the objective and its derivative. Check the argument to the loss when training appears mysteriously slow.

## Make the probability underflow on purpose

The common shift controls overflow. Test a different risk by separating the two scores by a thousand. Inspect both the loss and the training signal when the true class is extremely unlikely.

```python
import torch
import torch.nn.functional as F

scores = torch.tensor([[0., -1000.]], requires_grad=True)
target = torch.tensor([1])
naive = -scores.softmax(1)[0, 1].log()
loss = F.cross_entropy(scores, target)
loss.backward()
print(naive.item(), loss.item(), scores.grad.tolist())
assert torch.isinf(naive) and loss.item() == 1000
torch.testing.assert_close(scores.grad, torch.tensor([[1., -1.]]))
```

The tiny probability rounds to zero in the default precision. Its logarithm gives negative infinity. Working directly in log space preserves a loss of 1,000 and a gradient of `[1, −1]`. A descent step lowers the mistaken favorite and raises the true class. Clamping the probability to a small constant could hide how wrong the model is and flatten the gradient through the clamped region.

## Design an attention mask for an empty row

A sequence model excludes padding by replacing forbidden scores with negative infinity before softmax. A completely padded query has no legal keys. Predict what the max-shift computation does and design a policy for this case.

> Work through the maximum and the first subtraction when every entry is negative infinity.

### Worked solution

The maximum is negative infinity. Subtracting it from any entry gives an undefined difference. Detect empty rows from the Boolean validity mask before applying softmax. Give those rows safe finite temporary inputs, compute probabilities and then explicitly set their outputs to zero. Exclude them from loss reductions when they represent padding. Test that valid rows sum to one, masked positions contribute zero and empty rows have finite zero outputs and gradients.
