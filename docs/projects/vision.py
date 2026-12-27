"""Design a visual inspector

Run with Python and the course requirements. Use --reveal after your prediction.
https://dmoliveira.github.io/pytorch-atlas/#project/vision
"""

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


if __name__ == "__main__":
    import sys

    if "--json" in sys.argv:
        import json
        from contextlib import redirect_stdout

        with redirect_stdout(sys.stderr):
            rows, answer = study()
        print(json.dumps([rows, answer], allow_nan=False))
    else:
        rows, answer = study()
        print("Correct classifications out of 360 · Higher is better")
        print("Input | Linear | CNN | Vertical training")
        for row in rows:
            print(row[0], *(round(x, 4) for x in row[1:]), sep=" | ")
        if "--reveal" in sys.argv:
            print("Check", answer)
