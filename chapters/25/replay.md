# What changes when a neural network replaces the Q-table?

A small table can assign an independent number to every corridor action. With images or continuous sensor readings the number of possible rows quickly becomes impractical. A network can take a state vector and return one score per action, sharing information across similar inputs. That sharing also means correcting one prediction can move several others.

There is an additional dependence in reinforcement learning. The training target uses an estimate of future value. If the same parameters change the prediction and its target on every update, the regression problem moves while we try to solve it. A target network holds a snapshot of the parameters for several updates. Replay lets us draw transitions again even after the walker leaves a state.

The lab uses a particularly controlled form of replay. It stores the outcomes for every legal state-action pair in a deterministic corridor. A real agent would have to collect these experiences, possibly leaving large gaps. Having a complete set here lets us isolate the behavior of the network and compare its estimates with a known answer.

## Assemble a batch with one terminal transition

Each row has a chosen action and two online scores. Select the score for that action. Look up both scores for the successor in the frozen network and use the maximum only when a future remains. The discount is 0.9.

| Transition | Online scores (L, R) | Selected | Frozen next scores | Target |
| --- | --- | --- | --- | --- |
| 2 → 3, R | 0.6, 0.7 | 0.7 | 0.8, 1.0 | 0.90 |
| 3 → 4, R | 0.8, 0.9 | 0.9 | 7.0, 8.0 | 1.00 |
| 1 → 0, L | 0.5, 0.8 | 0.5 | 0.6, 0.7 | 0.63 |

All three errors have magnitude below one. With the default smooth L1 loss the contribution of each row is half its squared error in this range. The mean is `(0.20² + 0.10² + 0.13²) / 6 = 0.01115`. An incorrect terminal mask would make the second row dominate the entire update.

### Quick check

A nonterminal transition pays 0.2 and the frozen network reports successor values 0.3 and 0.8. At discount 0.9, what is its target?

> Use the larger successor value, then add the immediate reward without discounting it.

**0.92**. The target is `0.2 + 0.9 × 0.8`. The lab’s nonterminal rows all happen to have immediate reward zero.

## Inspect the two networks and the selected columns

The identity matrix `x` supplies a one-hot row for each square. Repeated state indices and alternating action indices produce eight transitions. Each batch samples 24 indices with replacement, so duplicates are expected. The function `gather` selects one column per row, and `squeeze(1)` turns the result into a length-24 vector matching the target.

The target network is a deep copy. Turning off its gradients keeps the future estimates outside the optimizer’s computation. Every thirty updates `load_state_dict` refreshes the copy. The online network learns between these synchronizations.

The recorded rightward values are about `[0.729, 0.808, 0.902, 1.0]`. Their slight differences from the exact table leave the greedy actions intact. A test of the greedy policy alone would also pass if both columns drifted upward together by a large amount.

## See which action scores receive a gradient

Isolate the gather and loss on two rows. Predict whether the score for an unselected action receives a direct gradient. Also inspect what a large error does to the size of the update signal.

```python
import torch
from torch.nn.functional import smooth_l1_loss

scores = torch.tensor([[0.2, 0.7], [3., 0.1]], requires_grad=True)
actions = torch.tensor([[1], [0]])
selected = scores.gather(1, actions).squeeze(1)
target = torch.tensor([0.9, 0.])
loss = smooth_l1_loss(selected, target)
loss.backward()
print(loss.item(), scores.grad)
torch.testing.assert_close(scores.grad, torch.tensor([[0., -0.1], [0.5, 0.]]))
```

The first residual of −0.2 gives −0.1 after averaging. The second residual of three lies in the linear region, so the gradient is capped at 0.5 for a batch of two. Both unused entries have zero direct gradient. Shared weights inside a network can still change an unselected score during the optimizer step.

## Decouple action selection from evaluation

The online network gives a successor scores `[0.6, 0.9]` while the frozen one gives `[0.8, 0.7]`. Compute the ordinary target and a Double DQN target for a zero-reward nonterminal transition. Why might the latter help?

> Let the online network select one index and ask the frozen network for that column.

### Worked solution

The ordinary target is `0.9 × 0.8 = 0.72`. The online network prefers the second action, so the Double DQN target uses `0.9 × 0.7 = 0.63`. Taking the maximum of noisy estimates tends to favor positive errors. Separating selection from evaluation can reduce that effect. The two networks still share training history, so their errors can remain correlated.
