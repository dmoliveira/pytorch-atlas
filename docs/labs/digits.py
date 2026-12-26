"""Train a digit recognizer

The scikit-learn digits bundle includes small grayscale images and integer labels. Divide pixel intensities by 16, add a channel axis and preserve class proportions in a stratified validation split. The images require no network download.

A convolution shares the same local pattern detector across locations. Pooling halves each spatial dimension. Eight maps of four by four become 128 features. Inspect a confusion matrix to learn which pairs of digits need attention.

How many values reach the classifier after the first convolution and pooling? Include channels in your count.

Padding keeps the convolution at 8 × 8 and produces eight channels. Max pooling halves each side to 4. The flattened row contains 8 × 4 × 4 = 128 features, which the final layer maps to ten scores.

Replace the convolutional model with Flatten and Linear(64, 10). Compare validation accuracy and parameter count over three seeds.

The linear baseline has 650 parameters. The CNN has 80 convolutional and 1290 classifier parameters. Accuracy depends on initialization and the optimization budget, so show all paired runs.

Which shape goes into this convolution?|[N, 1, 8, 8]|[N, 8, 8, 1]|[N, 64]

By default Conv2d interprets a batch as NCHW, with the channel before height and width.

scikit-learn · Handwritten digits dataset|https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
"""

import torch
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(2)
data = load_digits()
x = torch.tensor(data.images, dtype=torch.float32)[:, None] / 16
y = torch.tensor(data.target, dtype=torch.long)
a, b = train_test_split(range(len(y)), stratify=y, random_state=2)
net = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(128, 10),
)
opt = torch.optim.Adam(net.parameters(), lr=0.01)
for epoch in range(5):
    for ids in torch.tensor(a)[torch.randperm(len(a))].split(64):
        loss = nn.functional.cross_entropy(net(x[ids]), y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.inference_mode():
    pred = net.eval()(x[b]).argmax(1)
    print("accuracy", (pred == y[b]).float().mean().item())
    print(confusion_matrix(y[b], pred))
