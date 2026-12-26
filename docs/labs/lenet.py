"""Shrink LeNet and shift a digit

What happens when handwriting lands one pixel farther right? Build a small descendant of LeNet with two convolution stages, tanh activations, average pooling and a dense classifier. Use the bundled 8 by 8 digits, so kernel sizes, connectivity and the classifier differ from the original document reader.

Measure accuracy on untouched images and the same images translated one column with zero fill. Convolution shares weights across space. Downsampling, boundaries and the final dense layer still give the model ways to depend on location. Inspect individual changes before attributing every error to a lost stroke.

After two 2 by 2 pooling steps, how many features reach the first dense layer if the second convolution has 16 channels?

The two pooling operations reduce 8 × 8 to 4 × 4 and then 2 × 2. Sixteen maps with four values each yield 64 features per image.

Train a second model with random horizontal shifts of −1, 0 or 1 applied only to training images. Design a fair comparison.

Reuse the split, initial weights, minibatch order, number of updates and clean and shifted evaluation sets. Draw augmentation choices from a separate generator so that they do not change the shuffling sequence. Report both scores across several paired seeds.

Why avoid a circular roll in this test?|It wraps right-edge pixels into the left edge|It always deletes a channel|It changes the number of labels

A translation with a blank boundary discards pixels leaving the frame. A circular shift creates nonphysical wraparound strokes.

LeCun et al. · Gradient-Based Learning Applied to Document Recognition (1998)|https://bottou.org/papers/lecun-98h
"""

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.manual_seed(17)
torch.set_num_threads(1)
digits = load_digits()
x = torch.tensor(digits.images, dtype=torch.float32).unsqueeze(1) / 16
y = torch.tensor(digits.target, dtype=torch.long)
train, test = train_test_split(torch.arange(len(y)), random_state=5, stratify=y)
model = nn.Sequential(
    nn.Conv2d(1, 6, 3, padding=1),
    nn.Tanh(),
    nn.AvgPool2d(2),
    nn.Conv2d(6, 16, 3, padding=1),
    nn.Tanh(),
    nn.AvgPool2d(2),
    nn.Flatten(),
    nn.Linear(16 * 2 * 2, 32),
    nn.Tanh(),
    nn.Linear(32, 10),
)
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(10):
    for batch in train[torch.randperm(len(train))].split(64):
        loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
clean = x[test]
shifted = nn.functional.pad(clean[..., :-1], (1, 0))
with torch.inference_mode():
    model.eval()
    for label, images in [("original", clean), ("one right", shifted)]:
        pred = model(images).argmax(1)
        print(label, round((pred == y[test]).float().mean().item(), 3))
        assert pred.shape == y[test].shape
    assert not shifted[..., 0].any()
