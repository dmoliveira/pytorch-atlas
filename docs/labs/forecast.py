"""Forecast without looking ahead

A one-step forecast can use every reading available up to the prediction time. Build sliding windows of eight past readings and one target. Split by target time so a later label never appears in a training window.

Fit an autoregressive line with least squares and compare to predicting the latest reading. This is a rolling evaluation with actual history revealed at each step. A multi-step forecast made at a single cutoff cannot use those later measurements.

A 160-point series uses eight past values to predict the ninth. How many targets are available before and after the split at time 120?

With zero-based indexing, possible targets run from 8 through 159. Training uses indices 8 through 119, giving 112 examples. The next 40 targets form the evaluation period. The first evaluation input uses the observed values at 112 through 119.

Change the forecast horizon to four. Identify the last permitted feature and the first target in a window beginning at zero.

Use unfold(0, 12, 1), take columns 0 through 7 as input and column 11 as target. Adjust target times and keep the persistence baseline at column 7.

Why can a random split inflate validation performance?|Overlapping windows can expose future values|It removes periodicity|It prevents gradient computation

Adjacent windows often share almost all readings and a later training window can contain an earlier test target.

scikit-learn · Time series splits and gaps|https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
"""

import torch

torch.manual_seed(6)
series = torch.sin(torch.arange(160) * 0.22) + 0.05 * torch.randn(160)
windows = series.unfold(0, 9, 1)
x, y = windows[:, :8], windows[:, 8]
train = torch.arange(8, len(series)) < 120
w = torch.linalg.lstsq(x[train], y[train]).solution
for p in (x[~train, -1], x[~train] @ w):
    print("MAE", (p - y[~train]).abs().mean().item())
