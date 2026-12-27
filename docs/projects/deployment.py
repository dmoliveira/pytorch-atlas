"""Defend a deployment decision

Run with Python and the course requirements. Use --reveal after your prediction.
https://dmoliveira.github.io/pytorch-atlas/#project/deployment
"""

import torch
from torch import nn
from torch.nn import functional as F


def fit():
    rng = torch.Generator().manual_seed(81)
    x = torch.randn(2048, 4, generator=rng, dtype=torch.float64)
    truth = x @ x.new_tensor([2.4, -0.65, 0.34, 0.09]) + 0.5
    noise = torch.randn(len(x), generator=rng, dtype=x.dtype)
    y = (truth + 0.35 * noise > 0).double()
    model = nn.Linear(4, 1, dtype=x.dtype)
    opt = torch.optim.Adam(model.parameters(), lr=0.08)
    for _ in range(120):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(model(x).flatten(), y).backward()
        opt.step()
    return model.weight.detach().flatten(), model.bias.detach().item()


def decode_weights(weight, bits):
    limit = 2 ** (bits - 1) - 1
    scale = weight.abs().max() / limit
    integers = (weight / scale).round().clamp(-limit, limit).to(torch.int8)
    return integers * scale


def score(x, weight, bias):
    if x.ndim != 2 or x.size(1) != 4 or not x.isfinite().all():
        raise ValueError("Expected four finite features per row")
    return x @ weight + bias


def study():
    torch.set_num_threads(1)
    torch.manual_seed(53)
    w, bias = fit()
    w8, w4 = decode_weights(w, 8), decode_weights(w, 4)
    plain = torch.randn(
        1024, 4, dtype=w.dtype, generator=torch.Generator().manual_seed(82)
    )
    settings = [
        ("Reference", plain),
        ("Offset", plain + w.new_tensor([0.4, 0, 0, 0])),
        ("Gain", plain * w.new_tensor([1, 2, 1, 1])),
        ("Drift", plain + w.new_tensor([0, 0, 1, 2])),
    ]
    rows = []
    for name, x in settings:
        full = score(x, w, bias)
        low, tiny = score(x, w8, bias), score(x, w4, bias)
        guard = tiny.abs() <= 0.15
        reviewed = torch.where(guard, full, tiny)
        counts = [
            ((logit >= 0) != (full >= 0)).sum().item()
            for logit in (low, tiny, reviewed)
        ]
        rows.append([name, *counts])
        possible = tiny.abs() <= x.abs() @ (w - w4).abs()
        assert not (((tiny >= 0) != (full >= 0)) & ~possible).any()
        print(
            name,
            "reference reviews",
            guard.sum().item(),
            "certified reviews",
            possible.sum().item(),
        )
    for bad in [plain[:, :3], plain * float("nan")]:
        try:
            score(bad, w, bias)
        except ValueError:
            continue
        raise AssertionError("Invalid input accepted")
    # No more than one percent may change in any scenario.
    answer = max(row[2] for row in rows) - len(plain) // 100
    return rows, answer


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
        print("Decisions changed out of 1,024 · At most ten allowed per row")
        print("Scenario | 8-bit | 4-bit | 4-bit + review")
        for row in rows:
            print(row[0], *(round(x, 4) for x in row[1:]), sep=" | ")
        if "--reveal" in sys.argv:
            print("Check", answer)
