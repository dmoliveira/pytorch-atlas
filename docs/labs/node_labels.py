"""Learn from two labeled nodes

Two groups of sensors share a bridge. Only one sensor in each group has a label. Train a two-layer graph convolution on those two labels while allowing all node features and edges into the forward pass. Compare the predictions on the six other sensors with the hidden labels only after fitting.

This is transductive learning. The model sees the graph it will be evaluated on, so success here gives no evidence about an unseen graph. Features in this toy problem are noisy measurements. Neither a group identifier nor a held-out class label is supplied as an input. A dense matrix is convenient for eight nodes.

Can unlabeled nodes influence training even though their target labels are absent from the loss?

Yes. Their features participate in the graph multiplications. Their labels are not required to compute the loss on the two selected nodes.

Replace all edges except self-loops with zeros. What computation remains, and how should you compare the results?

The normalized adjacency becomes the identity. Each node passes independently through the same two-layer perceptron. Reuse features, initial weights, label mask and optimizer budget over several seeds to estimate the effect of graph structure.

Which operation would leak the hidden target labels?|Selecting the best epoch using all eight true labels|Propagating unlabeled features in a declared transductive task|Normalizing the fixed adjacency

Using the hidden labels to choose an epoch incorporates them into the fitting procedure. Reserve a separate validation mask for model selection.

Kipf & Welling · Semi-Supervised Classification with Graph Convolutional Networks (2016)|https://arxiv.org/abs/1609.02907
"""

import torch
from torch import nn

torch.manual_seed(4)
torch.set_num_threads(1)
a = torch.block_diag(torch.ones(4, 4), torch.ones(4, 4))
a[3, 4] = a[4, 3] = 1
s = a.sum(1).rsqrt()
mix = s[:, None] * a * s[None, :]
x = torch.tensor(
    [
        [-0.4, 1.0],
        [0.1, 0.5],
        [-1.0, 0.2],
        [-0.6, 0.8],
        [0.3, 0.5],
        [1.0, -0.2],
        [-0.1, -0.4],
        [0.9, 0.3],
    ]
)
train = torch.tensor([0, 7])
known = torch.tensor([0, 1])
hidden = torch.arange(1, 7)
first, last = nn.Linear(2, 8), nn.Linear(8, 2)
model = nn.ModuleList([first, last])
opt = torch.optim.Adam(model.parameters(), lr=0.03)


def predict():
    return last(mix @ first(mix @ x).relu())


for _ in range(100):
    loss = nn.functional.cross_entropy(predict()[train], known)
    opt.zero_grad()
    loss.backward()
    opt.step()

truth = torch.tensor([0, 0, 0, 1, 1, 1])
pred = predict()[hidden].argmax(1)
print(
    "unlabeled predictions",
    pred.tolist(),
    "correct",
    (pred == truth).sum().item(),
    "/ 6",
)
assert not torch.isin(train, hidden).any()
