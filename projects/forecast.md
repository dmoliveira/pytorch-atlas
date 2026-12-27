# Forecast a machine signal

An operator needs a load forecast at the next hour and at the end of a twelve-hour shift. A model that tracks the current reading closely may fall behind a changing daily cycle. Which baseline should it have to beat?

## Draw the timeline before fitting

The simulated signal contains 480 hourly readings. A daily sinusoid and a second oscillation with a twelve-hour period ride on a slowly rising baseline. Independent noise disturbs each reading. A spike of 1.2 units occurs at step 37 and every 55 hours after that.

At origin `t` the model sees the 24 readings from `t − 23` through `t`. Its four targets are `t + 1`, `t + 3`, `t + 6` and `t + 12`. With a training cutoff at hour 288, the last legal training origin is 275. The longest target lands at hour 287. An origin at hour 280 would use a target from the validation period.

Use 120 rolling validation origins from hour 288 through 407. At each origin, the recent observations become available, but the fitted parameters stay fixed. The last validation target is at hour 419. The reserved evaluation period begins at 432.

## Measure the cost of forecasting farther ahead

The persistence rule repeats the latest reading at every horizon. A linear fit combines all 24 lags with a separate output for each horizon. A gated recurrent unit reads the same window, compresses it into a twelve-dimensional state and predicts four values from the final state.

For the two fitted methods, estimate a common mean and standard deviation from the training windows. Undo the scaling before scoring. The code changes all readings after the first validation origin and checks that its input window stays fixed. Extend that check to the features of any new model you build.

```python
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
```

Mean absolute error (load units) · Lower is better

| Horizon | Persistence | Linear | GRU |

## Explain the horizon effect

At one hour, repeating the latest reading gives an error of about 0.178. At twelve hours it gives about 0.828. A twelve-hour shift reverses the daily sinusoid. If that component dominates, the value half a day ago is often a poor estimate of the value now.

The linear model stays near 0.11 across all four horizons. Its 24-hour window supplies a full period and the fit can combine distant lags. The GRU’s error is higher on this run. Its final state has to retain phase and level at the same time. Try a seasonal baseline that predicts hour `t + h` using hour `t + h − 24` before adding parameters to the GRU.

The four errors at one origin are related, and nearby origins share most of their histories. Comparing 480 predictions as independent observations would understate that dependence. Keep the error sequence in time order and inspect runs of large residuals.

## Calculate a twelve-hour improvement

Subtract the linear model’s twelve-hour error from the persistence error. How much error does the linear fit save on average? Round to four decimal places in the original load units.

> Use the last row. Compare the two estimates at the same horizon.

**0.7129** load units. The difference is `0.8285 − 0.1156`. The one-hour saving is much smaller. Pooling the four horizons into one score would make it difficult to see where the better forecast matters most.

## Identify the signal components

Plot the first 72 observations with their timestamps. Mark daily peaks, the rising baseline and the first spike. Compute the expected contribution of each sinusoid at hours 0, 6, 12 and 18.

Explain which parts could be forecast with a seasonal rule, and which parts would remain uncertain if you observed only the previous day.

## Validate the window builder

Make a short sequence whose values equal their timestamps. Print the history and all four targets for one origin. Check the first and last valid training origins against the cutoffs.

Alter a future value and verify that the history does not change. Repeat with a missing reading near the origin and document how you would represent it.

## Build a seasonal baseline

Add the previous day’s matching value as a fourth forecaster. For every horizon, show that the source timestamp is already available at the time of prediction.

Compare the seasonal and persistence rules with least squares. Report the error separately for each horizon and show how the trend affects the seasonal rule’s signed residual.

## Test a recurrent model

Vary just one of hidden width, lookback length or update budget. Preserve the original validation origins so both models face the same targets. Repeat with several initialization seeds.

Plot the learning curves and report validation error by horizon. Inspect the most recent hidden state of two windows with similar last readings but opposing trends.

## Detect a spike

Build an alarm from the one-hour prediction error. Choose a threshold on a calibration interval and evaluate the resulting alarm on a later validation interval. Explicitly distinguish prediction time from the moment the residual becomes available.

Count false positives, missed spikes and true detections. Assign a cost to a missed spike and a false alarm, then test how the preferred threshold changes with those costs.

## Send a shift report

Freeze the model and alarm threshold. Evaluate origins 432 through 467 so that the final twelve-hour target remains inside the series. Record the forecast error, detection counts and one notable failure.

Give a partner your origin list, split boundaries and exact command. Ask them to trace one forecast back to the raw readings and flag any input that was unavailable at prediction time.
