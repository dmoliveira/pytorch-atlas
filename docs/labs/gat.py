"""Let a node weigh its neighbors

A graph attention layer learns which neighboring features to emphasize. Project each node and score an ordered pair using a linear function of the two projections followed by a leaky ReLU. A masked row softmax normalizes the scores over the permitted neighbors of each receiver.

Split the attention vector into receiver and sender parts to avoid concatenating pairs explicitly. The small example still materializes every pair. Large sparse graphs would typically work on their edges instead. Keep the adjacency fixed and modify a remote feature to test one-hop locality.

Node zero can hear itself and node one. If node three changes, which entries of node zero’s attention row can move in one layer?

None. The only visible senders to node zero are zero and one. A change at three cannot alter the unmasked scores or their normalizer in this layer.

Remove every edge to node zero in its receiver row, including the self-loop. What do you need to handle?

Softmax over an all-masked row is undefined. Restore a self-loop, reject empty neighborhoods, or implement a deliberate fallback such as an all-zero message for isolated nodes.

Along which axis should each receiver’s attention sum to one?|Allowed senders|Projection channels|All receivers combined

Each query is a receiver. Its context is a weighted mixture of messages arriving along its own edges.

Veličković et al. · Graph Attention Networks (2017)|https://arxiv.org/abs/1710.10903
"""

import torch
from torch.nn import functional as F

torch.manual_seed(9)
x, w = torch.randn(4, 3), torch.randn(3, 2)
left, right = torch.randn(2, 2)
ids = torch.arange(4)
edges = (ids[:, None] - ids[None, :]).abs() <= 1


def attend(x):
    z = x @ w
    scores = F.leaky_relu((z @ left)[:, None] + (z @ right)[None, :], 0.2)
    p = scores.masked_fill(~edges, -torch.inf).softmax(1)
    return p, p @ z


p, y = attend(x)
torch.testing.assert_close(p.sum(1), torch.ones(4))
assert not p[~edges].any()
x[3] += 10
_, updated = attend(x)
torch.testing.assert_close(y[:2], updated[:2])
print("sender weights", p)
print("change per receiver", (updated - y).norm(dim=1))
