"""Open the gates of an LSTM

The long short-term memory idea separates a memory state from an exposed hidden state. Reconstruct the modern PyTorch cell, which includes the forget gate added in later work. Its combined affine output holds input, forget, candidate and output blocks in that order.

The forget gate scales the old memory. The input gate scales a proposed update. Their sum becomes the new cell state. The output gate selects how much of its squashed value to reveal. The direct memory path can preserve a signal across many steps when forget gates stay near one.

With input gates shut and a constant forget factor of 0.9, what fraction of a stored value remains after ten steps?

About 34.87% remains. With no new input, the multiplier is 0.9¹⁰. The output gate can hide this stored value without erasing it.

Set the output gate close to zero using a large negative output bias. Does that force the new memory to zero in the same step?

The output gate multiplies tanh of the new memory after the memory update. The exposed state nearly vanishes but the stored state can remain nonzero. In later steps the changed hidden state can affect the other gates.

Which gate directly scales the previous cell state?|Forget|Candidate|Output

The recurrence contains a term f times c from the previous step. The candidate contributes to a different, input-gated term.

Hochreiter & Schmidhuber · Long Short-Term Memory (1997)|https://pubmed.ncbi.nlm.nih.gov/9377276/
"""

import torch
from torch import nn
from torch.nn.functional import linear

torch.manual_seed(7)
cell = nn.LSTMCell(3, 4)
x, h, c = torch.randn(2, 3), torch.randn(2, 4), torch.randn(2, 4)
gates = linear(x, cell.weight_ih, cell.bias_ih) + linear(
    h, cell.weight_hh, cell.bias_hh
)
i, f, g, o = gates.chunk(4, dim=-1)
memory = f.sigmoid() * c + i.sigmoid() * g.tanh()
exposed = o.sigmoid() * memory.tanh()
actual_h, actual_c = cell(x, (h, c))
torch.testing.assert_close(actual_c, memory)
torch.testing.assert_close(actual_h, exposed)
print("mean forget gate", round(f.sigmoid().mean().item(), 3))
for factor in (0.5, 0.9, 0.99):
    print(f"constant {factor}   retained after ten steps {factor**10:.4f}")
