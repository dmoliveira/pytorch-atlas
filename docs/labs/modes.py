"""Separate training from inference

A validation result changes each time the same batch runs. Check dropout and batch normalization before blaming random sampling. During training dropout zeros random elements and scales survivors to preserve the expected activation.

Calling eval changes the behavior of modules such as dropout. Inference mode disables gradient bookkeeping. These operations control different mechanisms. A validation loop normally uses both and restores training mode before optimization resumes.

While dropout is in training mode, what two values can an input of one produce? What is its expected output?

With a drop probability of 0.5, half the outcomes are zero and the rest are scaled to 2. The expectation is 1. Inference mode disables gradient tracking but leaves the module’s training flag unchanged. Calling eval() makes dropout an identity.

Run the training-mode layer inside inference_mode twice. Then try eval outside inference_mode with a learnable linear layer.

Training dropout still draws masks inside inference_mode. An eval linear layer still creates a gradient graph when its weights require gradients and recording is enabled.

What switches off standard dropout?|model.eval()|optimizer.zero_grad()|torch.manual_seed(1)

Evaluation mode makes the dropout module an identity. Seeding only controls the random sequence.

PyTorch · Evaluation mode and gradient recording|https://docs.pytorch.org/docs/stable/notes/autograd.html#evaluation-mode-nn-module-eval
"""

import torch

torch.manual_seed(9)
model = torch.nn.Dropout(0.5)
x = torch.ones(12)
with torch.inference_mode():
    print(model(x), model(x))
    model.eval()
    print(model(x))
    torch.testing.assert_close(model(x), x)
