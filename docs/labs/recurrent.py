"""Carry state through a stream

A recurrent model summarizes the prefix of a sequence in a hidden vector. A gated recurrent unit learns how much past state to keep and how much candidate state to write. Each new sample can update a fixed-size memory.

A forward-only GRU should agree when run on a full stream or on consecutive chunks linked by the hidden state. With batch_first=True, the input is batch by time by features. The hidden state still begins with the layer and direction axis.

After four time steps, what is the shape of the hidden state? How many outputs from each sequence remain to be computed?

A single unidirectional layer, a batch of two and a hidden width of five give state shape [1, 2, 5]. Six of the ten time steps remain. Passing the state across the split makes their outputs match the last six of the uninterrupted pass.

Remove h from the second call. Compare the maximum discrepancy. When training across chunks, what would h.detach() change?

Resetting state discards history. Detaching preserves its numerical value while cutting the gradient path into earlier chunks, a form of truncated backpropagation.

Which dimension indexes time in this input?|Axis 1|Axis 0|Axis 2

The batch-first input has dimensions [2, 10, 3]. The hidden state has shape [1, 2, 5].

PyTorch · Gated recurrent units|https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html
"""

import torch

torch.manual_seed(2)
gru = torch.nn.GRU(3, 5, batch_first=True)
x = torch.randn(2, 10, 3)
full, _ = gru(x)
left, h = gru(x[:, :4])
right, _ = gru(x[:, 4:], h)
print(h.shape, (full[:, 4:] - right).abs().max())
torch.testing.assert_close(full, torch.cat((left, right), dim=1))
