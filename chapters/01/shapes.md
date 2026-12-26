# Can two instruments agree while reporting different numbers?

Two probes sit in the same wind tunnel. One consistently reads several degrees higher. A student concludes that the air is heating faster on that side. Before moving any equipment, separate two questions. How warm is each location on average? How much does each reading move around its own average? Those questions need different pieces of information, even though both start with the same six numbers.

A tensor is an array indexed along one or more axes. A single reading is a scalar with shape `[]`. Stacking three readings in time order gives a vector with shape `[3]`. Stacking two such vectors gives a matrix with shape `[2, 3]`. The shape says how many positions each index can take. Record a separate convention, `x[probe, time]`, to say what those positions mean. Reversing the order changes the meaning of every reduction.

A reduction combines several values into one. For a mean, picture sliding a finger along the axis you want to consume, adding the numbers you pass, then dividing by the number of stops. Every index that stays still labels an entry of the result.

## Separate the baseline from the change

Readings arrive at equal time intervals. Work in degrees Celsius and start with a calculation you can check on paper.

| Probe | 0 s | 5 s | 10 s | Row mean |
| --- | --- | --- | --- | --- |
| A | 16 | 19 | 22 | 19 |
| B | 23 | 26 | 29 | 26 |

Fix probe A and move along time. The sum is 57, so its mean is 19. Subtract 19 from each measurement to get `[−3, 0, 3]`. Repeat with B and its own mean of 26. The two centered rows coincide. Both probes gained 6 degrees over 10 seconds, an average rate of 0.6 degrees per second. The persistent offset has disappeared from the centered data.

Now fix the first instant and move down the probe axis. The average is 19.5. The other two column averages are 22.5 and 25.5. Removing these averages gives constant rows of −3.5 and +3.5. This calculation isolates the spatial difference while erasing the common increase. Neither result can tell you whether the offset came from calibration or a real temperature gradient. You would need an independent measurement, perhaps after swapping the probes.

### Quick check

The last reading of probe A rises from 22 to 28. What is the new mean of probe A in degrees Celsius?

> Only one reading changes. Spread its increase across all three time points.

**21** degrees. The total increases by 6, so the row mean increases by 2. The three centered readings become −5, −2 and 7.

## Follow one reading through the program

The decimal points in `torch.tensor` make the readings floating point. A mean can land between integers, and PyTorch expects floating or complex input for this operation. If a file produced an integer tensor, convert it with `x.float()` before averaging. The first print also gives the device where the values live.

Indexing with `x[1]` selects the second row because counting starts at zero. Trace `x[1, 2]` through the next lines. Its contribution enters the second row’s sum. When `keepdim=True` preserves a slot for time, the subtraction can reuse that row’s mean at all three positions. The final assertion checks the defining property of centering, allowing a tiny rounding error. It would also pass if a bug replaced every reading with zero. A second test should check that real variation survives.

## Test a calibration change

Predict what adding 10 degrees to one entire row will do to the centered signal. Test two properties independently. The baseline should move by a known amount, and differences over time should survive.

```python
import torch

raw = torch.tensor([[16., 19., 22.], [23., 26., 29.]])
shift = torch.tensor([[0.], [10.]])
adjusted = raw + shift

def center_time(values):
    return values - values.mean(dim=1, keepdim=True)

signal = center_time(adjusted)
print(adjusted.mean(1).tolist(), signal.tolist())
torch.testing.assert_close(signal, center_time(raw))
torch.testing.assert_close(signal.diff(dim=1), raw.diff(dim=1))
```

The means become 19 and 36. Both output rows still read `[−3, 0, 3]`. Algebra explains the cancellation. Adding a constant to every entry adds that same constant to the mean. A drifting offset would survive because it varies within the row. Try changing only the last reading by 10 and trace which check fails.

## Recover a missing minute

A logger reports the mean for each of two consecutive minutes. The first minute contains 60 valid samples with mean 20. The second contains only 15 valid samples with mean 28. A dashboard displays 24 for the combined period. Decide whether this is the mean of all observed samples and specify what a distributed logger should transmit.

> Reconstruct the sum hidden behind each mean. Give each observed sample one vote.

### Worked solution

The two sums are `60 × 20 = 1200` and `15 × 28 = 420`. The observed-sample mean is `1620 / 75 = 21.6`. The dashboard gave each minute equal weight. That answers a different question and assumes each minute’s available observations represent that minute fairly. Transmitting a sum and a valid count per interval lets a receiver combine any grouping without averaging the averages. If missingness depends on temperature, even 21.6 may give a biased picture of the complete two minutes. Keep the counts visible.
