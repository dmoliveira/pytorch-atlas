"""Exchange messages on a path

Imagine four sensors on a line. Only the first sees a pulse. A graph convolution mixes a node’s features with those of adjacent sensors. Add a self-loop at every node and divide each edge weight by the geometric mean of its endpoints’ degrees.

The symmetric mixing matrix is D⁻¹ᐟ² (A + I) D⁻¹ᐟ² where D includes the self-loops. Unlike a row mean, this operator need not preserve a constant feature on an irregular graph. Apply it repeatedly without a learned matrix or nonlinearity so we can see exactly how far information travels.

How many rounds are required before a signal at the first sensor can change the fourth?

Three. Every path from sensor one to sensor four contains at least three edges. Self-loops allow waiting but never shorten this path.

Set self_loops to False and rerun four rounds. At which times can the first node have a positive value?

On this bipartite path each step switches sides. With a pulse at the first node, only even steps can return to that side. Self-loops permit an additional wait at each node.

Can an ordinary one-hop layer carry new information across three edges at once?|No, three successive local steps are needed|Yes, symmetric normalization sends it everywhere|Yes, if the node has a self-loop

An off-diagonal entry is zero for non-neighbors. Multiplying the matrix three times includes walks of length three.

Kipf & Welling · Semi-Supervised Classification with Graph Convolutional Networks (2016)|https://arxiv.org/abs/1609.02907
"""

import torch

a = torch.diag(torch.ones(3), diagonal=1)
self_loops = True
a = a + a.T
if self_loops:
    a += torch.eye(4)
scale = a.sum(1).rsqrt()
mix = scale[:, None] * a * scale[None, :]
torch.testing.assert_close(mix, mix.T)
x = torch.tensor([1.0, 0.0, 0.0, 0.0])
for step in range(5):
    print(step, [round(t, 4) for t in x.tolist()])
    reachable = step >= 3 and (self_loops or step % 2 == 1)
    assert (x[-1].item() > 0) == reachable
    x = mix @ x
