# Design a visual inspector

A digit reader performs well on centered images. A small change in the camera mount shifts the writing one pixel down. Can a training change help without sacrificing too much accuracy on centered digits?

## Define the shift precisely

Use the 1,797 handwritten digits distributed with scikit-learn. Each image is an eight-by-eight array with intensity values from zero to sixteen. Divide by sixteen and add a channel axis to get `[N, 1, 8, 8]`. Keep 357 images aside, then divide the remaining 1,440 into 1,080 training images and 360 validation images. Both splits preserve class proportions approximately.

The transformation pads the image with a zero border and takes an eight-by-eight crop. Moving the image down gives it a black top row and discards the bottom row. A circular shift would move the lost ink to the top. Check the edge explicitly before trusting a result.

Choose the allowed clean loss before training. For example, if the original convolutional model reads 336 of 360 clean images correctly, a tolerance of three percentage points means the new model may lose at most ten correct predictions. Eleven would exceed the tolerance.

## Compare three classifiers on the same images

Fit a linear classifier, a small convolutional network and the same network with vertical translations. The convolution produces twelve feature maps. Two-by-two pooling reduces each from eight-by-eight to four-by-four, so the final classifier takes 192 features.

Both networks start from identical parameters and see the same minibatch order. An independent random generator chooses one vertical offset for each augmented batch. Evaluate all three models on the same 360 validation IDs with no shift, one pixel up, one pixel down and one pixel right. The horizontal shift probes a disturbance the augmentation never practiced.

```python
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F


def split_images():
    digits = load_digits()
    x = torch.from_numpy(digits.images).unsqueeze(1) / 16
    y = torch.from_numpy(digits.target).long()
    pool, final = train_test_split(
        torch.arange(len(y)), test_size=357, stratify=y, random_state=31
    )
    train, valid = train_test_split(
        pool, test_size=360, stratify=y[pool], random_state=41
    )
    assert len(torch.cat([train, valid, final]).unique()) == len(y)
    return x[train], y[train], x[valid], y[valid]


def move(x, dy, dx):
    padded = F.pad(x, (1, 1, 1, 1))
    return padded[..., 1 - dy : 9 - dy, 1 - dx : 9 - dx]


def fit(x, y, linear=False, augmented=False):
    torch.manual_seed(14)
    if linear:
        model = nn.Sequential(nn.Flatten(), nn.Linear(64, 10)).double()
    else:
        model = nn.Sequential(
            nn.Conv2d(1, 12, 3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(12 * 4 * 4, 10),
        ).double()
    opt = torch.optim.Adam(model.parameters(), lr=0.012)
    order = torch.Generator().manual_seed(21)
    shifts = torch.Generator().manual_seed(42)
    for _ in range(10):
        for idx in torch.randperm(len(y), generator=order).split(60):
            images = x[idx]
            if augmented:
                dy = int(torch.randint(-1, 2, (), generator=shifts))
                images = move(images, dy, 0)
            opt.zero_grad()
            F.cross_entropy(model(images), y[idx]).backward()
            opt.step()
    return model.eval()


def study():
    torch.set_num_threads(1)
    x, y, valid, labels = split_images()
    models = [fit(x, y, linear=True), fit(x, y), fit(x, y, augmented=True)]
    scores = []
    with torch.inference_mode():
        for name, dy, dx in [
            ("Clean", 0, 0),
            ("Up", -1, 0),
            ("Down", 1, 0),
            ("Right", 0, 1),
        ]:
            images = move(valid, dy, dx)
            correct = [
                (model(images).argmax(1) == labels).sum().item() for model in models
            ]
            scores.append([name, *correct])
        assert not move(valid, 0, 1)[..., 0].any()
        assert torch.equal(move(valid, 1, 0)[..., 1:, :], valid[..., :-1, :])
        assert all(0 <= n <= len(labels) for row in scores for n in row[1:])
    # Net gain across the two matched vertical shifts, in percentage points.
    answer = 100 * sum(row[3] - row[2] for row in scores[1:3]) / (2 * len(labels))
    return scores, answer
```

Correct classifications out of 360 · Higher is better

| Input | Linear | CNN | Vertical training |

## Look for a trade-off

The vertical training run gets 276 upward shifts right, compared with 176 for the original CNN. On downward shifts it gets 265 instead of 118. The improvement comes with a cost on clean inputs. Accuracy falls by 14 out of 360, about 3.89 percentage points. Under the example three-point tolerance this run fails the clean requirement.

Look at the horizontal result as well. The augmented classifier gets 140 right compared with 207 for the ordinary CNN. Training for one disturbance can move the errors somewhere else. Before choosing an augmentation policy, measure how often each disturbance occurs in the intended setting.

These are paired observations. The clean and shifted versions of a digit belong to the same source image. If you estimate variation by resampling images, carry all transformed versions of a selected image together. To study training randomness, repeat the experiment with different initializations and pair the two CNN runs within each seed.

## Measure the improvement on vertical shifts

Average the up and down accuracies with equal weights. How many percentage points does vertical augmentation gain over the original CNN? Give the result to two decimal places.

> Sum the two gains in correct predictions, divide by 720 predictions, then multiply by 100.

**34.31** percentage points. The gain is `(276 − 176) + (265 − 118) = 247` correct predictions. Dividing by 720 and multiplying by 100 gives approximately 34.31. The 720 predictions come from 360 distinct source images.

## Verify the image geometry

Make a tiny test image with one bright pixel in the top row and another near the center. Predict their positions after an upward shift and run the transform. Repeat for a downward shift.

Save the two transformed arrays and the original side by side. Identify the missing pixel and add a test that would fail if the function wrapped it to the opposite edge.

## Prepare an evaluation sheet

Record the split seeds and the number of examples of each digit. Verify that every transformed image inherits its parent’s split. Choose a primary disturbance and a maximum tolerable loss on clean images.

Calculate the implied minimum number of clean predictions for that tolerance. Keep the 357 final examples sealed while comparing recipes.

## Rebuild the linear baseline

Fit the linear model with the recorded update budget. Construct a confusion matrix with rows for the true digit and columns for the prediction. Check that the diagonal sum matches the clean hit count.

Inspect two errors by hand. For each one, write down the two highest class scores and which visual detail might distinguish the labels.

## Control the augmentation policy

Train with vertical, horizontal and mixed shifts using the same initial weights and batch order. Give every recipe the same number of updates. Keep a separate generator for augmentation.

Repeat with three seeds and report the paired change in clean and disturbed accuracy for each seed. Mark recipes that violate the clean tolerance before comparing their shifted scores.

## Inspect disagreement cases

For each shift, count images that only the original model gets right and images that only the augmented model gets right. Their difference should reproduce the change in correct counts.

Select one recovered digit and one newly broken digit. Inspect how much ink the transformation removed and whether the same mistakes cluster within a particular class.

## Defend a camera policy

Choose a training recipe and freeze the transformation and scoring rules. Evaluate the reserved images once. Provide accuracy by shift and digit, plus a confusion matrix for the most common disturbance.

Ask a peer to reproduce one disagreement from its image ID and seed. State whether you would change training, move the camera or collect more examples. Identify the observation that could change your decision.
