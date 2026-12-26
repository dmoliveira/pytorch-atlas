# Can a model pause halfway through a recording?

A device receives audio features in packets of four frames. A downstream model was trained on longer streams. Processing each packet as a brand-new sequence discards the context collected before the boundary. Processing the entire recording again after every packet repeats work and requires keeping all the frames. A recurrent model offers a third arrangement. Pass a compact hidden state from one packet to the next.

A recurrence has the form `hₜ = f(xₜ, hₜ₋₁)`. The same function processes every time step. Its state summarizes the prefix that came before the next input. A gated recurrent unit, GRU, learns how much of its old state to carry and how much candidate information to insert. Its gates depend on the current input and previous state.

It helps to separate three questions. What numerical state should continue? Which stream does each state belong to? How far should gradients travel during training? A program can answer the first correctly and still mix up two customers’ recordings or keep an entire hour of intermediate activations alive.

## Carry a scalar state across a boundary

Use a simple fixed update `h_new = 0.5h_old + 0.5x` and initialize the state to zero. The first packet holds 4 and 8. The second holds 2 and 0. Compare continuing the state with restarting it at the second packet.

| Time | Input | Continued state | Restart at time 3 |
| --- | --- | --- | --- |
| 1 | 4 | 2 | 2 |
| 2 | 8 | 5 | 5 |
| 3 | 2 | 3.5 | 1 |
| 4 | 0 | 1.75 | 0.5 |

The first frame of packet two combines the new value 2 with the existing state 5. A restart discards the contribution `0.5 × 5 = 2.5`. At the next frame the gap falls to 1.25. With this recurrence, information from the missing state decays by a factor of one half per step. A learned gate can make the amount retained depend on the sequence.

### Quick check

If the next input is 6, what state follows 1.75 on the uninterrupted path?

> Take half of the old state and half of the new input.

**3.875**. The previous contribution is 0.875 and the input contributes 3. The packet boundary has no role in the recurrence.

## Match the GRU’s state and output axes

The lab passes two sequences of ten frames, each frame with three features. `batch_first=True` puts the batch axis first in the input and per-step output. The hidden state has its own convention, `[layers × directions, batch, hidden size]`. One forward layer, two streams and five hidden coordinates give `[1, 2, 5]`.

The first call on the prefix returns both the four per-step outputs and the final state. The next call consumes six more steps starting from that state. Concatenating along dimension 1 restores the original time order. The equality check works here because the recurrence is unidirectional, parameters are fixed and there is no stochastic transformation between chunks. A bidirectional encoder would also need information from future frames.

## Break continuity without changing any shapes

A streaming scheduler reverses the batch order before the second packet. Try passing the old hidden tensor unchanged and compare with reordering it along its batch dimension.

```python
import torch

torch.manual_seed(11)
cell = torch.nn.GRU(1, 2, batch_first=True)
x = torch.tensor([[[1.], [2.]], [[-3.], [-4.]]])
full, _ = cell(x)
_, h = cell(x[:, :1])
order = torch.tensor([1, 0])
second = x[order, 1:]
bad, _ = cell(second, h)
good, _ = cell(second, h[:, order])
print((bad - good).abs().max().item())
torch.testing.assert_close(good, full[order, 1:])
assert not torch.allclose(bad, good)
```

Both calls return the same shape. Only the reordered state reproduces the reference. Keep a mapping from stable stream IDs to states, and remove a state when that stream ends. Test transitions where one stream finishes early and a new one enters the batch.

## Bound the training history

During training a single stream contains 10,000 steps. You want forward context across the whole stream but a gradient path limited to each block of 100. How should you handle the hidden state, and what long-range signal would this choice lose?

> Distinguish discarding a numerical value from disconnecting the computation that produced it.

### Worked solution

Carry the final hidden tensor into the next block using `h = h.detach()` at the boundary. Compute the block loss and backpropagate within that block. Detachment keeps the values while ending the earlier gradient path. An error at step 101 can use the state from step 100 in its prediction, but it cannot send a direct derivative back through the computation at step 100. Shared parameters still learn from losses in other blocks. Compare several truncation lengths on a task where the relevant cue may occur before a boundary.
