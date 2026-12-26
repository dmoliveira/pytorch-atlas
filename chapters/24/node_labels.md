# What can a model learn from two labels on eight nodes?

Imagine eight documents in two tightly linked groups. You know the topic of one document per group. Each document has text features, and links between them are observable. Could you classify the six remaining documents? The answer depends on what was visible when you fitted the model and whether linked documents tend to have similar labels.

A graph classifier can use the entire feature matrix and adjacency while evaluating its training loss on a small subset of rows. This setting is called transductive learning. The unlabeled documents participate in the computation because their features appear in messages. Their hidden target labels must stay outside the optimization and any decision about when to stop training.

In an inductive task the system must also handle documents or networks absent during fitting. The difference changes how we design the split. A demonstration on a single fixed graph can measure the first task very well while leaving the second question open. Write down the intended deployment before drawing a conclusion from the accuracy.

## Trace influence through a bridge

Take two groups `{0,1,2,3}` and `{4,5,6,7}`. Within each group every node connects to all four members including itself. A single undirected bridge joins nodes three and four. Training labels occur only at nodes zero and seven. Track which input features could affect each supervised output after two rounds.

| Labeled receiver | Within one round | Additional node in round two | Total reachable inputs |
| --- | --- | --- | --- |
| 0 | 0, 1, 2, 3 | 4 | 5 |
| 7 | 4, 5, 6, 7 | 3 | 5 |

All eight feature rows appear somewhere in the union. Two bridge endpoints can affect both training outputs. That tells us where gradients could flow through the computational graph. Particular weights or inactive ReLU units may still produce a zero derivative. Reachability is a necessary condition for a local feature to matter.

### Quick check

Keeping all self-loops and the bridge, how many message-passing rounds are needed before the feature at node zero can reach node seven?

> Travel from zero to the first bridge endpoint and from the second endpoint to seven.

**3**. The path is `0 → 3 → 4 → 7`. With two rounds the two labeled outputs have overlapping neighborhoods even though neither sees the other labeled input directly.

## Separate the feature mask from the target mask

The lab builds a block diagonal adjacency and adds the bridge explicitly. Degree normalization gives each bridge endpoint a different scale from the other members. The expression `mix @ x` aggregates all eight rows before the first linear transformation. ReLU then lets a second round combine learned features.

The selection `predict()[train]` happens after both rounds. The loss receives two rows of logits and two integers in `known`. Registering the two layers in a `ModuleList` makes their parameters available together to Adam while the function specifies the actual computation.

Only after the hundred updates does the program compare the six remaining predictions with `truth`. The recorded six successes are plausible on this graph because the groups line up with the classes. The disjoint-index assertion catches one kind of leakage. It cannot detect graph edges built from information collected after the prediction deadline.

## Measure which features touch the loss

Replace the learned transformations with two simple neighborhood averages. Differentiate one receiver’s score with respect to all eight readings. Predict which entries should be positive before running the probe.

```python
import torch

a = torch.block_diag(torch.ones(4, 4), torch.ones(4, 4))
a[3, 4] = a[4, 3] = 1
p = a / a.sum(1, keepdim=True)
x = torch.arange(8., requires_grad=True)
score = (p @ (p @ x))[0]
grad, = torch.autograd.grad(score, x)
print(grad)
assert grad.nonzero().flatten().tolist() == [0, 1, 2, 3, 4]
torch.testing.assert_close(grad[4], torch.tensor(0.05))
torch.testing.assert_close(grad.sum(), torch.tensor(1.))
```

The only two-step route from four to zero passes through three. The first average assigns it one fifth, the second one quarter, yielding 0.05. The derivatives sum to one because each averaging row does. Reintroducing the trained layers would make the sensitivities depend on their coefficients and the nonlinearities.

## Evaluate new papers without looking ahead

A team predicts subject categories for newly posted papers. It trains on a citation graph collected in December and claims to simulate decisions made in June by masking all labels after May. Identify a source of future information and design an evaluation with a meaningful baseline.

> Ask which citations could be observed the moment each June paper arrived.

### Worked solution

The December graph includes later papers and incoming citations that June authors could never have observed. Their edges can alter both messages and normalized degrees. Reconstruct a snapshot up to each decision time, permit only features and references available then, and fit preprocessing on past data. Choose settings on an earlier time window and reserve June for final evaluation.

Compare with a text-only classifier on the same arriving papers. Break down results by the number of available links, especially for papers with no references. That reveals whether the graph helps under the actual constraints of the task.
