# Calibrate a sensor

A robot has to stop one metre from a wall. Its distance sensor reports voltage, and the same wall produces different voltages on cold and warm days. Which calibration would you use as the robot approaches?

## Decide where accuracy matters

If a test covers distances from 0.5 to 3.5 metres, a model can do well on average and still miss the stopping point. Start by reporting errors in three distance bands. The first band contains the stopping point. Every band gets 40 of the 120 equally spaced reference distances.

We will generate the voltage with `3 / (1 + distance) + 0.006 × (temperature − 20)` and add independent noise with a standard deviation of 0.012 volts. In this expression the distance is in metres and the temperature is in degrees Celsius. The signal changes rapidly near the wall and slowly farther away. A fixed voltage error can therefore cause a much larger distance error at the far end.

Imagine two readings of 1.50 and 1.53 volts at 20 °C. Ignoring noise, invert the equation to get `3 / voltage − 1`. The distance estimate falls from 1.00 to about 0.96 metres. At 0.75 volts, the same increase of 0.03 volts moves the estimate from 3.00 to about 2.85 metres. A single error budget in volts hides this difference.

## Compare a constant, a line and a neural network

Fit on two 120-row sweeps at 10 and 30 °C. Keep the entire sweep at 20 °C for validation. Standardize the two input columns with the training mean and standard deviation. The target stays in metres, so the mean absolute error has an immediate physical interpretation.

The constant predicts the median training distance. The line fits voltage, temperature and an intercept with least squares. The network has 16 hidden units, a tanh activation and one output. Both fitted models minimize squared error. We evaluate their absolute errors on the same 120 examples. Keep the distinction between the training objective and the reporting metric in mind as you read the code.

```python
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
```

Mean absolute error (metres) · Lower is better

| Distance band | Median | Line | Network |

## Inspect a disagreement

The line has nearly the same error across the three bands. The network reduces the near-band error from 0.2096 to 0.1272 metres, yet its far-band error increases. The overall scores are close because the gains at one end offset the losses at the other. Compare the near and far results before deciding which model to test next.

The voltage is smooth in distance, but the network only sees two temperatures. Interpolating between them is an experiment in its own right. A small training loss cannot tell you how well the network handles an intermediate temperature. Test this by fitting the same model again with an additional training sweep at 15 °C. Keep the 20 °C validation sweep fixed.

A useful diagnostic is signed error, calculated as prediction minus reference distance. If the robot thinks the wall is farther away than it really is, the error is positive. A mean absolute error of five centimetres can describe either a consistent five-centimetre overestimate or errors of both signs. Plot the signed residuals around one metre to tell these cases apart.

## Check the far end

At the far end, how much higher is the network’s mean absolute error than the line’s? Give the difference in metres to four decimal places.

> Use the Far row. Subtract the line’s error from the network’s error.

**0.0826** metres. The difference is `0.2917 − 0.2091`, or about 8.26 centimetres. The network’s near-band advantage is about 8.24 centimetres. A decision based only on the combined mean would hide both changes.

## Trace the units through one reading

Choose a temperature and a reference distance. Calculate the noise-free voltage, then work backward with the inverse formula. Record the units of the two fitted coefficients and explain how standardizing the inputs changes those units.

Test the sign of the residual on a prediction that is too large. Sketch how that error would affect a controller that stops when the estimated distance first falls below one metre.

## Establish a validation boundary

Draw a diagram of the sweeps at 10, 20 and 30 °C. Label the two training sweeps and the validation sweep. Reserve a new temperature outside that range for a final evaluation. Choose the noise seed before fitting a model and record it privately until the comparison is frozen.

Add an assertion that checks for disjoint sweep IDs. Explain why splitting individual measurements at random would answer a different question about the operating temperature.

## Add a physical baseline

Subtract the known temperature term from the measured voltage, then apply the inverse formula. Declare the minimum corrected voltage you will accept before computing a reciprocal. Keep a count of rejected inputs and show how they affect the comparison.

Use the training sweeps to estimate the temperature coefficient instead of assuming it is known. Compare the physical estimate, the line and the network on identical validation locations. Keep the known-coefficient result as a reference.

## Test a change in calibration

Choose either a new training temperature or a narrower network. Record your prediction for near-band error before running the change. Compare at least three paired initializations on the same validation sweep. Show each pair of results and the mean paired difference.

Plot predictions against reference distances with a thin diagonal for perfect calibration. Mark a one-metre interval around the stopping point and inspect the largest positive residual there.

## Probe the limits of the instrument

Simulate saturation by clipping high voltages. Work out which distances can now produce the same reading. Add a case outside the calibrated range and decide whether the system should reject it, flag it or return an estimate with an uncertainty interval.

Compare errors by distance band before and after clipping. Include a test for a voltage near zero and a second test for an invalid temperature. Record the input, expected behavior and actual outcome.

## Make a recommendation

Freeze the model, preprocessing and rejection rule. Evaluate the reserved temperature once. Report signed error near one metre, overall mean absolute error and the number of rejected readings. Include the size of every group.

Give a partner a fresh environment, the exact command, your seeds and the plot. Ask them to reproduce one point and explain why the model with the lowest average error might be a poor choice for a specific stopping distance.
