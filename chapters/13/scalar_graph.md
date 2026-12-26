# Why must a backward engine wait for every consumer?

Consider a small expression in which one intermediate result is used three times. During the forward calculation we would like to compute that intermediate once and reuse its value. During the backward calculation we need the effects of all three uses. Confusing “one stored value” with “one contribution” is a common way to get a plausible derivative that is wrong.

The central idea behind a scalar engine such as Andrej Karpathy’s micrograd is to represent arithmetic as a directed acyclic graph. Each operation creates a node holding a value. Its incoming dependencies record which values it used and how its output changes locally with each input. The engine can then differentiate any expression built from operations whose local rules it knows.

For a final scalar `L`, the number stored as the gradient of node `a` means `∂L/∂a`. If `b` depends on `a`, one contribution is `(∂L/∂b)(∂b/∂a)`. Add this term for every use of `a`. Reverse topological order ensures the accumulated derivative of a node is complete before it is propagated to earlier inputs.

## Draw a shared intermediate three times, store it once

Use `a = x²`, `b = a + 1`, `c = a × b` and `L = c + a`. At `x = 2` the forward values and completed reverse derivatives fit into a small trace.

| Node | Forward value | Incoming derivative contributions | Total |
| --- | --- | --- | --- |
| L | 24 | Seed | 1 |
| c | 20 | 1 | 1 |
| b | 5 | 1 × 4 | 4 |
| a | 4 | 1 + 5 + 4 | 10 |
| x | 2 | 10 × 2 + 10 × 2 | 40 |

The direct addition into `L` contributes one to `a`. The multiplication contributes `b = 5`. The path through `b` contributes four. If you immediately visited `x` after processing the direct addition, you would propagate only the first unit of influence. Waiting for all consumers gives ten. Multiplying `x` by itself uses the same node in two argument positions, each contributing twenty.

### Quick check

Keep the same graph and set `x = −2`. What is the signed derivative of the final result with respect to x?

> The square leaves a, b and c unchanged. Revisit the two local slopes in the multiplication that produces a.

**-40**. The accumulated derivative at a remains ten. Both multiplication edges now have local slope −2, giving −20 each.

## Distinguish visited nodes from repeated edges

The lab’s `Scalar` records a list of pairs for each result. Addition records a local slope of one for both operands. Multiplication records the opposite operand’s forward value. ReLU records one for a positive input and zero otherwise, choosing zero at its corner.

`visit` recursively processes dependencies before appending the current node. The set `seen` ensures a shared node appears in the schedule once. The list of edges still contains both appearances in `x * x`. Reversing the schedule processes the output first. Its gradient starts at one because the output changes one-for-one with itself.

At `x = 3`, the direct path in `x * x + x` contributes one and the two multiplication paths contribute three each. Replacing `+=` by assignment would discard earlier paths. Replacing the edge list by a set of identical parent-slope pairs would lose one multiplication edge. These are different implementation errors with different symptoms.

## Inspect the same graph inside PyTorch

Rebuild the four-node trace, retain the intermediate gradients you want to inspect, and compare the result against a separately expanded polynomial. Predict which intermediate has the largest derivative before the input itself.

```python
import torch

x = torch.tensor(2., requires_grad=True)
a = x * x
b = a + 1
c = a * b
for node in (a, b, c):
    node.retain_grad()
loss = c + a
loss.backward()
trace = [node.grad.item() for node in (c, b, a, x)]
print(loss.item(), trace)
assert trace == [1., 4., 10., 40.]
assert x.grad == 4 * x.detach() ** 3 + 4 * x.detach()
```

Expanding the expression gives `L = x⁴ + 2x²`, with derivative `4x³ + 4x`. Agreement at the input confirms the total. Agreement at each intermediate localizes failures. Retaining every activation on a large network costs memory, so start with a few nodes near a suspected branch.

## Fix a backward pass that doubles on the second call

A student reuses the same scalar graph for a second backward pass. The engine resets only the output gradient to one. Intermediate nodes retain contributions from the first call. Explain why this can corrupt even a leaf gradient that was manually cleared, and design a test.

> Start with the two-operation chain `a = x × x` and `L = a + a`. Trace the stored derivative at a on both calls.

### Worked solution

At `x = 2` the first call gives `∂L/∂a = 2` and leaf gradient 8. If a still holds two, the second call adds two more and propagates four through the square. Even with a fresh leaf buffer the result becomes 16. Clear all reachable temporary derivatives before seeding a new pass. If accumulating across batches is desired, maintain that sum separately. Test repeated calls on both a chain and a graph with shared branches.
