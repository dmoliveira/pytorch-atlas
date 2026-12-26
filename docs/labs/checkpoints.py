"""Restore model state

Saving a model means preserving its learned tensors and enough information to reconstruct the computation. A state dictionary names parameters and persistent buffers. An architecture definition gives those names meaning.

This round trip uses memory as a file. It loads into a fresh model on CPU and compares outputs for a known input. For resumable training, also save optimizer and scheduler state, step, random generators and data position. Only load trusted artifacts.

How many scalar parameters must be restored for a two-input, one-output linear layer? Which output equality should hold?

The state contains two coefficients and one bias. For the input [3, 4], both networks evaluate 3w₁ + 4w₂ + b with identical values after loading, even though their initializations differed.

Change the destination to Linear(3, 1). Read the size mismatch. Which extra information would make a file self-describing?

Save input and output dimensions, feature order, normalization statistics and a schema version alongside weights. Construct the correct destination before loading.

Which test catches a silent change to the forward computation?|Compare predictions on fixed inputs|Check the file extension|Count bytes

Parameter names can match even when a different activation changes the function.

PyTorch · Saving and reloading model state|https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html
"""

from io import BytesIO

import torch

torch.manual_seed(4)
net = torch.nn.Linear(2, 1)
buf = BytesIO()
torch.save(net.state_dict(), buf)
buf.seek(0)
restored = torch.nn.Linear(2, 1)
restored.load_state_dict(torch.load(buf, map_location="cpu", weights_only=True))
x = torch.tensor([[3.0, 4.0]])
print(restored(x))
torch.testing.assert_close(net(x), restored(x))
