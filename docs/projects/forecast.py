"""Forecast a machine signal

Run with Python and the course requirements. Use --reveal after your prediction.
https://dmoliveira.github.io/pytorch-atlas/#project/forecast
"""

import math

import torch
from torch import nn


def load_series():
    gen = torch.Generator().manual_seed(207)
    t = torch.arange(480, dtype=torch.float64)
    daily = torch.sin(2 * math.pi * t / 24)
    load = 2 + 0.003 * t + 0.6 * daily + 0.25 * torch.cos(4 * math.pi * t / 24)
    load += 0.08 * torch.randn(t.shape, generator=gen, dtype=t.dtype)
    load[37::55] += 1.2
    return load


def windows(series, origins, horizons):
    history = series[origins[:, None] - torch.arange(23, -1, -1)]
    future = series[origins[:, None] + horizons]
    return history, future


def study():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    signal = load_series()
    h = torch.tensor([1, 3, 6, 12])
    # For training, even the longest horizon ends before the cutoff.
    train = torch.arange(23, 288 - int(h.max()))
    valid = torch.arange(288, 408)
    x, y = windows(signal, train, h)
    held, target = windows(signal, valid, h)
    assert train[-1] + h.max() < valid[0]
    assert valid[-1] + h.max() < 432
    later = signal.clone()
    later[valid[0] + 1 :] += 100
    torch.testing.assert_close(windows(later, valid[:1], h)[0], held[:1])
    mean, scale = x.mean(), x.std()
    a, b = (x - mean) / scale, (held - mean) / scale
    z = (y - mean) / scale
    fit = torch.cat([a, torch.ones_like(a[:, :1])], dim=1)
    weights = torch.linalg.lstsq(fit, z).solution
    linear = torch.cat([b, torch.ones_like(b[:, :1])], dim=1) @ weights
    encoder = nn.GRU(1, 12, batch_first=True).double()
    head = nn.Linear(12, len(h)).double()
    optimizer = torch.optim.Adam([*encoder.parameters(), *head.parameters()], lr=0.018)
    for _ in range(110):
        state = encoder(a.unsqueeze(-1))[1][0]
        optimizer.zero_grad()
        (head(state) - z).square().mean().backward()
        optimizer.step()
    with torch.inference_mode():
        prediction = head(encoder(b.unsqueeze(-1))[1][0])
        forecasts = [held[:, -1:], mean + scale * linear, mean + scale * prediction]
        mae = torch.stack([(guess - target).abs().mean(0) for guess in forecasts])
    rows = [[f"{k} h", *values.tolist()] for k, values in zip(h.tolist(), mae.T)]
    answer = mae[0, -1] - mae[1, -1]
    return rows, answer.item()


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
        print("Mean absolute error (load units) · Lower is better")
        print("Horizon | Persistence | Linear | GRU")
        for row in rows:
            print(row[0], *(round(x, 4) for x in row[1:]), sep=" | ")
        if "--reveal" in sys.argv:
            print("Check", answer)
