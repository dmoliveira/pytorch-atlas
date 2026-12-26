"""Compare logistic regression with a one-hidden-layer network on four shapes.

python examples/decision_surface.py --data spirals --width 32 --steps 500
python examples/decision_surface.py --reference runs/boundaries

The normal command uses the course's frozen inputs and weights so that you can
compare a run against the JavaScript playground. --reference instead generates
new inputs, runs all sixteen combinations through autograd and writes verification files.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import make_circles, make_moons
from sklearn.model_selection import train_test_split
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (0, 4, 12, 32)
DATASETS = ("moons", "rings", "xor", "spirals")
DTYPE = torch.float64


def make_data(name, n=384):
    """Return coordinates, binary labels and a fixed, stratified split."""
    rng = np.random.default_rng(23)
    if name == "moons":
        x, y = make_moons(n_samples=n, noise=0.13, random_state=23)
        x = x - np.array([0.5, 0.25])
    elif name == "rings":
        x, y = make_circles(n_samples=n, factor=0.5, noise=0.09, random_state=23)
        x *= 1.35
    elif name == "xor":
        corners = np.tile([[-1, -1], [-1, 1], [1, -1], [1, 1]], (n // 4, 1))
        x = 0.78 * corners + rng.normal(0, 0.34, (n, 2))
        y = (corners[:, 0] != corners[:, 1]).astype(int)
    else:
        assert name == "spirals"
        y = np.tile([0, 1], n // 2)
        r = np.repeat(np.linspace(0.11, 1.48, n // 2), 2)
        angle = 3.1 * r + math.pi * y + rng.normal(0, 0.13, n)
        x = np.column_stack([r * np.cos(angle), r * np.sin(angle)])
        x += rng.normal(0, 0.025, (n, 2))
    train, validation = train_test_split(
        np.arange(n), test_size=n // 3, stratify=y, random_state=42
    )
    assert not np.intersect1d(train, validation).size
    rows = [[round(a, 7), round(b, 7), int(c)] for (a, b), c in zip(x.tolist(), y)]
    return {
        "train": [rows[i] for i in train],
        "validation": [rows[i] for i in validation],
    }


def build(width):
    torch.manual_seed(7)
    if width == 0:
        return nn.Linear(2, 1, dtype=DTYPE)
    return nn.Sequential(
        nn.Linear(2, width, dtype=DTYPE),
        nn.Tanh(),
        nn.Linear(width, 1, dtype=DTYPE),
    )


def flat(model):
    return nn.utils.parameters_to_vector(model.parameters()).detach().tolist()


def initial_conditions():
    return dict(
        data={name: make_data(name) for name in DATASETS},
        initial={str(width): flat(build(width)) for width in WIDTHS},
    )


def run(bundle, name="moons", width=12, steps=500, rate=0.1, decay=0.001):
    def split(key):
        values = torch.tensor(bundle["data"][name][key], dtype=DTYPE)
        return values[:, :2], values[:, 2]

    x, y = split("train")
    vx, vy = split("validation")
    model = build(width)
    initial = torch.tensor(bundle["initial"][str(width)], dtype=DTYPE)
    assert initial.numel() == sum(p.numel() for p in model.parameters())
    nn.utils.vector_to_parameters(initial, model.parameters())
    opt = torch.optim.SGD(model.parameters(), lr=rate, momentum=0.9, weight_decay=decay)
    criterion = nn.BCEWithLogitsLoss()

    @torch.no_grad()
    def metrics(inputs, labels):
        scores = model(inputs).flatten()
        return dict(
            loss=criterion(scores, labels).item(),
            hits=((scores >= 0) == labels).sum().item(),
        )

    checkpoints = []
    for step in range(steps + 1):
        if step in {0, 1, 10, 50, 100, 250, 500, steps}:
            checkpoints.append(
                dict(
                    step=step,
                    train=metrics(x, y),
                    validation=metrics(vx, vy),
                    weights=flat(model),
                )
            )
        if step == steps:
            break
        opt.zero_grad()
        cost = criterion(model(x).flatten(), y)
        cost.backward()
        opt.step()
    return checkpoints


def export(folder):
    folder.mkdir(exist_ok=False, parents=True)
    bundle = initial_conditions()
    records = []
    for name in DATASETS:
        for width in WIDTHS:
            history = run(bundle, name, width)
            records.append(dict(name=name, width=width, history=history))
            print(name, width, history[-1]["validation"], flush=True)
    for file, obj in [("surfaces", bundle), ("surface-reference", records)]:
        with (folder / (file + ".json")).open("x") as f:
            json.dump(obj, f, separators=(",", ":"), allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--data", choices=DATASETS, default="moons")
    parser.add_argument("--width", type=int, choices=WIDTHS, default=12)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--rate", type=float, default=0.1)
    parser.add_argument("--decay", type=float, default=0.001)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.reference:
        export(args.reference)
    else:
        if (
            not 0 <= args.steps <= 5000
            or not 0 < args.rate <= 1
            or not 0 <= args.decay <= 1
        ):
            parser.error("Choose 0–5000 steps, rate in (0, 1] and decay in [0, 1]")
        data = json.loads((ROOT / "docs/surfaces.json").read_text())
        for record in run(
            data, args.data, args.width, args.steps, args.rate, args.decay
        ):
            fit, held = record["train"], record["validation"]
            print(
                f"{record['step']:4d}  train {fit['loss']:.6f}  "
                f"validation {held['loss']:.6f}  correct {held['hits']}/128"
            )
