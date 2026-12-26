# How can a memory be present but temporarily hidden?

A sequence model reads a reminder early in a document and needs it many words later. Ideally it can store the reminder, avoid overwriting it and decide when it should influence the output. The long short-term memory cell, LSTM, maintains two related vectors. The cell state carries memory. The hidden state exposes a controlled view of that memory.

Three sigmoid gates produce values between zero and one for every coordinate. The forget gate `f` scales the previous cell state. The input gate `i` scales a proposed update `g` produced by tanh. The new memory is `c_new = f ⊙ c_old + i ⊙ g`. The output gate `o` then produces `h_new = o ⊙ tanh(c_new)`. Each product is elementwise.

The gates depend on the current input and previous hidden state, so they can respond to context. The additive update also gives a direct path through memory. Holding the other inputs fixed, the direct derivative of a new memory coordinate with respect to its predecessor is its forget factor. A full derivative through many steps also includes indirect routes through the hidden state and future gates.

## Separate storage, writing and exposure

Trace one coordinate by hand. Begin with memory 2. Use idealized gates, including exact zeros and ones for clarity. A finite sigmoid approaches those extremes without attaining them in exact arithmetic.

| Step | Forget f | Input i | Candidate g | Output o | New memory |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.5 | 1 | 0.5 | 0 | 1.5 |
| 2 | 1 | 0 | −0.8 | 0 | 1.5 |
| 3 | 0.8 | 0 | 0.2 | 1 | 1.2 |

At step one, half the original memory survives and another 0.5 is written. The visible hidden value is zero. Step two preserves that memory and ignores the negative candidate. Step three exposes `tanh(1.2)`, about 0.834, after a small decay. An observer who recorded only the first two hidden outputs would miss a stored value carried across both steps.

### Quick check

Start again from memory 2. Use a forget factor of 0.75, an input gate of 0.5 and a candidate of −0.4. What is the next cell state?

> Add the retained memory to the gated candidate. The output gate does not enter this update.

**1.3**. The retained term is 1.5 and the new write is −0.2. A closed output gate could still conceal the result.

## Unpack the two affine maps in the program

The cell receives input width three and hidden width four. Each affine map produces sixteen numbers per example so that all four gate-related vectors can be computed together. The code adds contributions from `weight_ih` and `weight_hh`, including both biases, then chunks the result in input, forget, candidate and output order.

Sigmoid applies to the three gates. Tanh applies to the candidate and then again to the updated memory before exposure. The reference module returns hidden state first and cell state second. The assertions compare both results independently, a useful protection against accidentally swapping the tuple.

The printed average forget gate near 0.446 describes one random call. Raising that average to a power would not generally predict the retained memory of a real sequence. Each coordinate sees a sequence of changing factors and new writes.

## Compare memory paths with equal average gates

Use two ten-step schedules with the same arithmetic mean forget factor. Set new writes to zero and compare the amount that remains. Also check the derivative through this simplified memory path.

```python
import torch

gates = torch.tensor([[.8] * 10, [.65, .95] * 5], dtype=torch.float64)
initial = torch.ones(2, dtype=torch.float64, requires_grad=True)
state = initial
for f in gates.T:
    state = f * state
grad, = torch.autograd.grad(state.sum(), initial)
print(gates.mean(1).tolist(), state.tolist())
torch.testing.assert_close(gates.mean(1), gates.new_full((2,), .8))
torch.testing.assert_close(grad, gates.prod(1))
assert state[0] > state[1]
```

The constant schedule retains about 0.107. The alternating schedule retains about 0.090. For a common positive arithmetic mean the geometric mean is largest when the factors are equal. Even one small gate can erase a large fraction of past memory.

## Choose a gate for a target half-life

Assume constant forget factor f, no new writes and a desired retention of half the initial value after 20 steps. Solve for f. If the gate preactivation consists only of a bias, estimate the bias producing that factor.

> The direct retention is `f²⁰`. Invert the sigmoid with the natural logarithm of the odds.

### Worked solution

Set `f = 0.5^(1/20)`, about 0.966. The corresponding log odds are `log(f / (1 − f))`, approximately 3.345. In a cell with two bias vectors their forget-block contributions add, so this number describes their combined preactivation when the other inputs vanish. During training, data-dependent gate terms, new writes and other gradient paths can change the effective retention substantially.
