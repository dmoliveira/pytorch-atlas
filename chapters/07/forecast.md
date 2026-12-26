# What information existed when the prediction was made?

A campus server team wants tomorrow’s request volume. Yesterday’s logs are available. Tomorrow’s realized traffic and the average of the entire semester are unavailable. A faithful evaluation reconstructs what the forecasting process could have known at each decision time. A table of finished historical records can easily contain columns that violate this rule.

Define the forecast origin as the index of the latest available reading. A lookback of `L` includes that reading and the preceding `L − 1` values. A horizon of `h` means predicting the value `h` steps after the origin. For a window starting at `s`, the last input index is `s + L − 1` and the target index is `s + L − 1 + h`.

Compare your predictor with a simple persistence forecast, which repeats the latest observation. A slowly changing series can make this rule difficult to beat at short horizons. If the process strongly follows a weekly cycle, a second useful baseline repeats the corresponding value from last week.

## Build a two-step prediction table

Use ten observations indexed 0 through 9, a lookback of three and a horizon of two. The target cutoff is 7. We will fit on target indices below 7 and measure the rest. Each row skips the unobserved step between origin and target.

| Start | Input indices | Origin | Target | Partition |
| --- | --- | --- | --- | --- |
| 0 | 0, 1, 2 | 2 | 4 | Fit |
| 1 | 1, 2, 3 | 3 | 5 | Fit |
| 2 | 2, 3, 4 | 4 | 6 | Fit |
| 3 | 3, 4, 5 | 5 | 7 | Evaluate |
| 4 | 4, 5, 6 | 6 | 8 | Evaluate |
| 5 | 5, 6, 7 | 7 | 9 | Evaluate |

This table exposes a second boundary. The first evaluation prediction is made at origin 5. Fitting once on every target below 7 would already use target 6, which was unavailable at that origin. For a model frozen before the first evaluation prediction, stop fitting at target 5. A rolling refit can add later labels only after they arrive. Checking input slices alone would miss this error.

### Quick check

For a single frozen model evaluated from origin 5 onward, how many of the listed fitting rows have known targets by that first origin?

> Compare each candidate target with the origin, including measurements at the origin itself.

**2**. Targets 4 and 5 are available. Target 6 enters history one step later.

## Reconstruct the one-step lab split

`series.unfold(0, 9, 1)` creates 152 overlapping windows from 160 readings. In each window the first eight values form the features and the ninth is the target. Target indices begin at 8. The training mask includes 8 through 119, giving 112 targets. The remaining 40 begin at 120 with origin 119. Here the one-step horizon makes the fit boundary line up with the first decision.

`lstsq` chooses coefficients minimizing squared error on the training rows. The evaluation loop reports mean absolute error for persistence and for the fitted linear predictor. The recorded errors are about 0.147 and 0.046. Later evaluation rows use real earlier evaluation values as inputs. This simulates repeated one-step predictions as new observations arrive.

## Contrast rolling observations with a single issue date

Imagine being asked for a three-step forecast at one instant. Compare persistence with and without receiving updates after the original issue time.

```python
import torch

series = torch.tensor([2., 4., 6., 8., 10., 12.])
future = series[3:]
updated = series[2:-1]
frozen = series[2].expand_as(future)

def mae(pred):
    return (pred - future).abs().mean()

print(updated.tolist(), frozen.tolist(), mae(updated).item(), mae(frozen).item())
assert mae(updated) == 2 and mae(frozen) == 4
```

Rolling predictions are 6, 8 and 10. The fixed-origin prediction repeats 6 three times. Its final error is six units. Both methods obey a persistence rule, but only one gets updates. Label the evaluation protocol beside the metric so a reader can tell which service was actually tested.

## Plan a four-step backtest

A series has indices 0 through 199. Use twelve past readings and a horizon of four. The first evaluation target is 160. The model is trained once with all labels available at its first forecast origin. Find the first and last eligible training targets and count the training rows. Identify the first evaluation feature range.

> The earliest target follows a complete lookback plus the horizon. Work backward from 160 for the latest known reading.

### Worked solution

The first origin is 11 and the first target is 15. Predicting target 160 requires origin 156. Labels through 156 are available then, so the fitting targets run from 15 through 156 inclusive, a total of 142. The first evaluation features cover 145 through 156. Targets 157, 158 and 159 lie between the fitting and evaluation blocks. They must stay out of this initial fit even though each precedes the first evaluation target.
