"""Does training on translations help the small LeNet-style network?

python examples/digit_robustness.py
python examples/digit_robustness.py --report runs/digit-study.json

Paired comparison on the same digits split used in the lesson. The assignment
is fixed in advance. This is an exploratory analysis of that split, not an
independent replication. A separate random generator drives augmentation.
"""

import argparse
import json
from pathlib import Path

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn


def slide(images, offsets):
    """Positive offsets move ink right. Fill exposed pixels with zero."""
    padded = nn.functional.pad(images, (1, 1))
    x = torch.arange(images.size(-1)) + 1 - offsets[:, None]
    return padded.gather(3, x[:, None, None, :].expand_as(images))


def train_one(x, y, train, test, seed, augment, *, on_fit=None):
    torch.manual_seed(seed)
    aug_rng = torch.Generator().manual_seed(seed + 100)
    model = nn.Sequential(
        nn.Conv2d(1, 6, 3, padding=1),
        nn.Tanh(),
        nn.AvgPool2d(2),
        nn.Conv2d(6, 16, 3, padding=1),
        nn.Tanh(),
        nn.AvgPool2d(2),
        nn.Flatten(),
        nn.Linear(64, 32),
        nn.Tanh(),
        nn.Linear(32, 10),
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(10):
        for ids in train[torch.randperm(len(train))].split(64):
            batch = x[ids]
            if augment:
                offsets = torch.randint(-1, 2, (len(ids),), generator=aug_rng)
                batch = slide(batch, offsets)
            loss = nn.functional.cross_entropy(model(batch), y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()

    counts, predictions = [], []
    with torch.no_grad():
        model.eval()
        for dx in (-1, 0, 1):
            shifted = slide(x[test], torch.full_like(test, dx))
            pred = model(shifted).argmax(1)
            counts.append((pred == y[test]).sum().item())
            predictions.append(pred[:12].tolist())
    if on_fit is not None:
        on_fit(model, seed, augment, x[test[:12]])
    return dict(seed=seed, augmented=augment, correct=counts, predictions=predictions)


def study(seeds=(17, 31, 53), *, on_fit=None):
    torch.set_num_threads(1)
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).unsqueeze(1) / 16
    y = torch.tensor(digits.target, dtype=torch.long)
    train, test = train_test_split(torch.arange(len(y)), random_state=5, stratify=y)
    torch.testing.assert_close(slide(x, torch.zeros_like(y)), x)
    torch.testing.assert_close(
        slide(x, torch.ones_like(y)), nn.functional.pad(x[..., :-1], (1, 0))
    )
    assert not torch.isin(train, test).any()
    rows = []
    print("Seed   training       left   clean   right")
    for seed in seeds:
        for augment in (False, True):
            row = train_one(x, y, train, test, seed, augment, on_fit=on_fit)
            scores = [v / len(test) for v in row["correct"]]
            mode = "translated" if augment else "original"
            print(
                f"{seed:4d}   {mode:12} " + " ".join(f"{v:6.1%}" for v in scores),
                flush=True,
            )
            rows.append(row)

    # Use a fixed prefix for the gallery, including successes and failures.
    return dict(
        test_size=len(test),
        offsets=[-1, 0, 1],
        rows=rows,
        images=(x[test[:12], 0] * 16).int().tolist(),
        labels=y[test[:12]].tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = study()
    if args.report:
        args.report.parent.mkdir(exist_ok=True, parents=True)
        with args.report.open("x") as file:
            json.dump(result, file, indent=1)
            file.write("\n")
