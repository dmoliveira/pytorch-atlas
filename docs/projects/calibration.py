"""Calibrate a sensor

Run with Python and the course requirements. Use --reveal after your prediction.
https://dmoliveira.github.io/pytorch-atlas/#project/calibration
"""

import torch
from torch import nn


def readings(temperature, seed):
    # Each range supplies the same number of measurements.
    distance = torch.linspace(0.5, 3.5, 120, dtype=torch.float64)
    noise = torch.randn(
        distance.shape,
        dtype=distance.dtype,
        generator=torch.Generator().manual_seed(seed),
    )
    voltage = 3 / (1 + distance) + 0.006 * (temperature - 20) + 0.012 * noise
    features = torch.stack([voltage, torch.full_like(distance, temperature)], dim=1)
    return features, distance


def study():
    torch.set_num_threads(1)
    torch.manual_seed(9)
    cold, warm = readings(10, 10), readings(30, 30)
    x, y = (torch.cat(pair) for pair in zip(cold, warm))
    held, target = readings(20, 20)
    mean, scale = x.mean(0), x.std(0)
    x, held = (x - mean) / scale, (held - mean) / scale
    ones = torch.ones(len(x), 1, dtype=x.dtype)
    design = torch.cat([x, ones], dim=1)
    coefficients = torch.linalg.lstsq(design, y).solution
    torch.testing.assert_close(
        design.T @ (design @ coefficients - y),
        torch.zeros(3, dtype=x.dtype),
        atol=1e-10,
        rtol=0,
    )

    model = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 1)).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(400):
        loss = (model(x).squeeze(1) - y).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.inference_mode():
        line = held @ coefficients[:2] + coefficients[2]
        estimates = torch.stack(
            [y.quantile(0.5).expand_as(target), line, model(held).squeeze(1)]
        )
        errors = (estimates - target).abs()
    groups = ["Near", "Middle", "Far"]
    bands = errors.reshape(3, 3, 40).mean(2)
    torch.testing.assert_close(bands.mean(1), errors.mean(1))
    rows = [[name, *values.tolist()] for name, values in zip(groups, bands.T)]
    rows.append(["All", *errors.mean(1).tolist()])
    # A single range can matter more than the aggregate.
    answer = bands[2, 2] - bands[1, 2]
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
        print("Mean absolute error (metres) · Lower is better")
        print("Distance band | Median | Line | Network")
        for row in rows:
            print(row[0], *(round(x, 4) for x in row[1:]), sep=" | ")
        if "--reveal" in sys.argv:
            print("Check", answer)
