"""Follow a gradient through time

A one-dimensional recurrence repeatedly applies tanh(w h). How sensitive is the final state to the initial state? At each step multiply the running derivative by w times one minus the squared new state. The product of many local slopes can become extremely small or large.

At an initial state of zero this network stays exactly at zero, yet the derivative can grow because each slope equals w. A small nonzero starting state can eventually saturate tanh and reduce the later slopes. Compare the derivative product with the gradient through the unrolled PyTorch graph.

With w = 1.2, h₀ = 0 and 30 steps, does a zero final state imply a zero gradient?

No. At zero, tanh has unit slope. The derivative product is 1.2³⁰, about 237.38, despite the zero output.

Replace the recurrence with a linear one. How does the derivative depend on the initial state? Compare it with tanh at an initial state of 0.5.

For the linear map the derivative is w raised to the number of steps regardless of the input. With tanh the local factors also include 1 − h² and depend on the trajectory. Update the manual slope calculation to match each variant.

Why can gradient clipping leave a vanishing gradient unchanged?|Clipping limits large norms without amplifying tiny ones|It discards the hidden states|It changes tanh into a linear map

A norm cap rescales a gradient only above the chosen maximum. It cannot restore information already lost through a chain of small derivatives.

Pascanu, Mikolov & Bengio · On the difficulty of training recurrent neural networks (2013)|https://proceedings.mlr.press/v28/pascanu13.html
"""

import torch

for w, start in [(0.8, 0.0), (1.2, 0.0), (1.2, 0.5)]:
    initial = torch.tensor(start, dtype=torch.float64, requires_grad=True)
    state, slope = initial, torch.ones_like(initial)
    for _ in range(30):
        state = (w * state).tanh()
        slope *= w * (1 - state.detach().square())
    (automatic,) = torch.autograd.grad(state, initial)
    torch.testing.assert_close(automatic, slope)
    print(f"w={w}   start={start}   end={state.item():.5g}   derivative={slope:.5g}")
