# How far can a faulty sensor influence its neighbors?

Four sensors lie along a pipe. A spike appears at the first one, and a controller at the far end uses readings from its immediate neighbors. A single local update cannot deliver that spike across the whole pipe. The graph tells us which values the controller can possibly see after each round.

Represent a graph with an adjacency matrix `A`. Row `i` lists senders to receiver `i`. Multiplying `A @ x` adds their readings. On a busy junction that sum grows with the number of neighbors. A useful layer controls the scale while allowing information from several neighbors to mix. A self-loop adds a route for the sensor to carry its own value forward.

The graph convolution in this lesson uses symmetric normalization. Let `d[i]` count neighbors including the self-loop. Each edge receives weight `1 / sqrt(d[i] d[j])`. High-degree senders and receivers both reduce the contribution of an individual edge. In a learned graph convolution we can also transform feature channels with a shared matrix and apply a nonlinearity. Here we isolate the movement of the signal.

## Follow the only three-step route

Number the sensors from zero. With self-loops the two endpoints have degree two and the inner sensors have degree three. Starting with one unit at node zero, the first update leaves half at node zero and sends `1 / sqrt(6)` to node one. The other two entries are still zero.

| Round | Furthest new receiver | Weight on the last edge | Signal there |
| --- | --- | --- | --- |
| 0 | 0 | Initial condition | 1 |
| 1 | 1 | 1 / √6 | 0.4082 |
| 2 | 2 | 1 / 3 | 0.1361 |
| 3 | 3 | 1 / √6 | 0.0556 |

There is just one walk of length three from zero to three. Multiplying the three factors gives `1 / 18`. Waiting on a self-loop takes a round, so any walk that waits arrives later. Once several walks can arrive together we must add all their products. Matrix multiplication does exactly that.

### Quick check

Extend the pipe to five nodes with the same self-loop rule. What is the denominator of the first arriving signal at node four, written as a fraction with numerator one?

> The endpoint factors are unchanged. The path now contains two inner-to-inner transitions.

**54**. The weights multiply to `1 / (√6 × 3 × 3 × √6)`. It takes four updates to get there.

## Trace the broadcast along each axis

The call to `torch.diag` places three ones just above the diagonal. Adding the transpose supplies the reverse edges. After adding the identity, `a.sum(1).rsqrt()` constructs the inverse square roots in one pass. The column-shaped `scale[:, None]` rescales receivers, and the row-shaped `scale[None, :]` rescales senders.

The assertion comparing `mix` to its transpose checks a property of this undirected graph. The loop prints the current reading before updating it, so the line marked zero is the initial condition. At round four the end reading has grown to about 0.0926 as several walks contribute. If self-loops are removed, a walk changes sides of the bipartition on every step. The Boolean test for reachability encodes the resulting parity constraint. It assumes positive edge weights and no cancellation between signals.

## Compare symmetric mixing with a neighborhood mean

Suppose every sensor already reads one. Would one update preserve that agreement? Compare two normalization rules and try a different candidate for a stable signal.

```python
import torch

a = torch.eye(4) + torch.diag(torch.ones(3), 1) + torch.diag(torch.ones(3), -1)
d = a.sum(1)
s = d.rsqrt()
symmetric = s[:, None] * a * s[None, :]
average = a / d[:, None]
flat = torch.ones(4)
print(average @ flat, symmetric @ flat)
torch.testing.assert_close(average @ flat, flat)
torch.testing.assert_close(symmetric @ d.sqrt(), d.sqrt())
assert not torch.allclose(symmetric @ flat, flat)
```

The row average preserves a constant. Symmetric mixing produces about 0.908 at the endpoints and 1.075 in the middle. Its stable vector is proportional to `sqrt(d)`. Multiplying by the sender’s inverse square root first turns those square roots into ones, summing yields degrees, and the receiver factor restores the square roots. This distinction matters when interpreting smooth predictions on a network with hubs.

## Choose a depth for two connected buildings

Two dense sensor networks share a single bridge. A source is two edges from its bridge endpoint and a target is three edges beyond the other endpoint. What depth is necessary for influence? Would training a much deeper stack guarantee a useful prediction?

> Count the bridge itself. Then consider which other signals must cross that same edge.

### Worked solution

At least six local layers are needed because the shortest route contains `2 + 1 + 3` edges. Reaching the target is only a structural condition. Many sources must share a limited representation on the bridge, and repeated averaging can make originally different nodes hard to distinguish. Measure the change at the target after perturbing the source and compare depths with residual connections. If physical constraints permit, a justified long-range edge can shorten the path.
