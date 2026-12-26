"""Train XOR without autograd

Two switches control a lamp that lights only when they disagree. No straight line separates the four corners by label. Give the model a hidden layer that bends its representation, then use the chain rule from the previous labs to train every parameter by hand.

For binary cross-entropy with logits, the derivative with respect to each logit is the predicted probability minus the label, divided here by four. Compute all gradients before writing any parameter. Using the new output weights to differentiate an old hidden activation silently mixes two models in one update.

If tanh becomes the identity, can the two affine layers still represent XOR?

No. Composing affine maps leaves a single affine map. A threshold on that score makes a line in the original plane, and no line separates the opposite corners.

Make all hidden columns identical at initialization and give them identical output weights. Compare hidden activations after training.

Identical units receive identical gradients and remain interchangeable. The network effectively has one scalar tanh feature, which can only yield a linear decision boundary here. Independent initialization breaks this symmetry.

Which quantity is propagated back to the hidden outputs?|The logit derivative times the transpose of the output weights|The raw labels|The updated input weights

For a row-vector forward product hV the reverse map multiplies the incoming gradient by Vᵀ.

Andrej Karpathy · Neural Networks Zero to Hero|https://karpathy.ai/zero-to-hero.html
"""

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

torch.manual_seed(4)
x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
w, b = torch.randn(2, 6), torch.zeros(6)
v, c = torch.randn(6, 1), torch.zeros(1)
for step in range(501):
    h = (x @ w + b).tanh()
    logits = h @ v + c
    if step in (0, 50, 500):
        print(
            step, "loss", round(binary_cross_entropy_with_logits(logits, y).item(), 4)
        )
    if step == 500:
        break
    d = (logits.sigmoid() - y) / len(y)
    hidden = (d @ v.T) * (1 - h.square())
    grads = (x.T @ hidden, hidden.sum(0), h.T @ d, d.sum(0))
    for parameter, gradient in zip((w, b, v, c), grads):
        parameter -= 0.5 * gradient

print("lamp", (logits > 0).int().flatten().tolist())
assert torch.equal(logits > 0, y.bool())
