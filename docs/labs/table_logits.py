"""Turn a count table into a neural layer

A bigram model is a linear classifier in disguise. Encode the previous letter as a one-hot vector. Multiplying by a square weight matrix selects one row, exactly as an embedding lookup would. Softmax converts that row of logits into a distribution.

Initialize the weights to the logarithms of positive, smoothed counts. Row normalization emerges from softmax automatically. Fit to the same smoothed target by weighting each log probability by its count. At this initialization the gradient vanishes even though the loss stays positive. Randomness in the data cannot be eliminated by a better optimizer.

If every logit in one row increases by 30, which probabilities move?

All probabilities stay fixed up to floating-point error. A shift multiplies each exponential and their sum by the same positive factor.

Remove the pseudo-counts only from the loss weights. Which direction will gradient descent push the zero-count entries?

With unsmoothed targets, those entries should have probability zero. Their gradient is the row frequency times a positive predicted probability, divided by total frequency. A descent step lowers their logits.

Why is the optimal cross-entropy positive here?|A context can have multiple successors|Softmax probabilities sum to zero|One-hot vectors are too short

At a perfect fit to the empirical distribution, the cross-entropy equals its entropy. Ambiguous transitions carry positive entropy.

Andrej Karpathy · makemore, bigram models|https://github.com/karpathy/makemore
"""

import torch
from torch.nn import functional as F

raw = torch.tensor([[0.0, 2.0, 1.0], [2.0, 0.0, 2.0], [1.0, 2.0, 0.0]])
counts = raw + 0.5
w = counts.log().requires_grad_()
ids = torch.arange(3)
logits = F.one_hot(ids, 3).float() @ w
torch.testing.assert_close(logits, w[ids])
p = logits.softmax(-1)
torch.testing.assert_close(p, counts / counts.sum(1, keepdim=True))
torch.testing.assert_close((logits + 30).softmax(-1), p)
loss = -(counts * logits.log_softmax(-1)).sum() / counts.sum()
loss.backward()
print(p.detach())
print(f"loss {loss:.4f}   largest gradient {w.grad.abs().max():.2g}")
assert w.grad.abs().max() < 1e-6
