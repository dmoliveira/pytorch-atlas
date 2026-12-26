# Could sorting the input file change a graph prediction?

A molecular dataset can list the same atoms in several orders. The prediction for the oxygen atom should follow that atom wherever it appears in the file. A prediction for the mass of the whole molecule should stay fixed. These are two related tests for whether the computation respects what the rows mean.

A permutation simply rearranges rows. Call its matrix `P`. A node layer is permutation equivariant if rearranging the input nodes rearranges the output in the same way. A graph-level prediction is invariant if it stays the same. Summing the rows of an equivariant layer gives an invariant representation because every row still appears once.

Edges require special care. A matrix has a receiver index and a sender index, so the new adjacency is `P A Pᵀ`. The features become `P X`. For a shared projection `W`, multiplying gives `(P A Pᵀ)(P X)W = P A X W` because the middle permutations cancel. A pointwise nonlinearity commutes with the row rearrangement. This short proof is a specification for a test we can run on every new graph layer.

## Rearrange three stations by hand

Stations A, B and C form a path with self-loops. Their scalar readings are 2, 5 and 11. Each station sums its neighborhood. Reorder the input to C, A, B while preserving the physical links.

| New position | Station | Senders in new indices | Sum |
| --- | --- | --- | --- |
| 0 | C | 0, 2 | 11 + 5 = 16 |
| 1 | A | 1, 2 | 2 + 5 = 7 |
| 2 | B | 0, 1, 2 | 11 + 2 + 5 = 18 |

The old sums were `[7, 18, 16]`. Their new order is `[16, 7, 18]`. Both total 41. If we leave the old adjacency in place, row zero receives the first two readings in the new file, giving `11 + 2 = 13`. All tensor shapes still match. A shape check alone lets this mistake pass.

### Quick check

The previous output is `[4, 9, 12, 20]`. Reorder it by zero-based indices `[2, 0, 3, 1]`. What value is now in row two?

> Read the third entry of the index array and use it to look up the old value.

**20**. The new vector is `[12, 4, 20, 9]`. Row two takes its value from old row three.

## Read both sides of the equality in the lab

The shared matrix `w` maps three input channels to two outputs. Every node uses those same coefficients. The function `layer` aggregates along edges, projects channels and applies `tanh` independently to each entry. Random features help distinguish nodes that a constant input might leave indistinguishable.

The expression `a[p][:, p]` first gathers receiver rows, then gathers sender columns. The related expression `a[p, p]` would select paired elements and lose a dimension. The reference on the right of `assert_close` uses `original[p]` because the network returns one row per node. Summing along dimension zero removes that index, giving the second test.

The deliberately misaligned computation changes the features alone. The recorded maximum discrepancy is about 0.574, despite a consistent error of zero for the valid transformation. Use a numerical tolerance because different summation orders can produce tiny floating-point differences.

## Discover a bug that graph pooling can hide

On a regular graph, all nodes have the same number of outgoing connections. Try shuffling the features alone. Predict whether a check on the total sum will detect the mistake in a linear layer.

```python
import torch

a = torch.eye(4)
a += a.roll(1, 1) + a.roll(-1, 1)
x = torch.tensor([1., 2., 4., 8.])
p = torch.tensor([0, 2, 1, 3])
expected = (a @ x)[p]
broken = a @ x[p]
print(expected, broken)
torch.testing.assert_close(expected.sum(), broken.sum())
assert not torch.allclose(expected, broken)
```

Every feature occurs three times in the pooled sum. Both totals are 45 even though individual receivers get the wrong information. A nonlinear activation or irregular degree pattern can expose the issue in some graphs. Keeping the per-node test directly checks the property the layer promises.

## Test a graph with two different kinds of nodes

A course recommender stores student features `X`, course features `Y` and a rectangular enrollment matrix `E` with students as rows. Students are reordered by `P` and courses by `Q`. How should you transform the inputs and verify a student update `E Y`?

> Identify the index that disappears during the product and make its two transformations cancel.

### Worked solution

Use `P X`, `Q Y` and `P E Qᵀ`. Then `(P E Qᵀ)(Q Y) = P E Y`. The result should follow the student ordering. An implementation can randomly reorder the two sets independently and compare the new student rows with the gathered original output. Reusing the student permutation on both dimensions would assume a correspondence between two unrelated sets, and can fail silently when the two counts happen to match.
