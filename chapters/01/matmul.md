# How does one layer produce several predictions?

A fabrication shop records the number of panels and brackets in each order. Estimates for cutting time and assembly time depend on both counts. Write the estimation rule for one station first. Multiply each count by its minutes per item, add those contributions and include a fixed setup time. The weighted sum is called a dot product. Adding a fixed offset, the bias, makes the complete rule an affine function.

Which quantities should stay fixed when another order arrives? The counts change. The minutes per item and setup time belong to the station. Store the new order in a new row of the input and keep one row of coefficients per station. This separation is the pattern behind a fully connected layer. Learning will eventually tune the coefficients. Here we set them by hand so we can audit the computation.

Write `B` for the batch size, `I` for the number of input features and `O` for the number of outputs. A single score is `y[b, o] = Σᵢ x[b, i] w[o, i] + bias[o]`. Index `i` disappears into the sum. The free indices `b` and `o` determine the shape of the answer.

## Price two orders in minutes

Cutting takes two minutes per panel and one per bracket, plus five minutes to set up. Assembly takes one minute per panel and three per bracket, plus two minutes of preparation. Compute all contributions before looking at the matrix expression.

| Order | Panels | Brackets | Cutting | Assembly |
| --- | --- | --- | --- | --- |
| A | 4 | 2 | 8 + 2 + 5 = 15 | 4 + 6 + 2 = 12 |
| B | 1 | 5 | 2 + 5 + 5 = 12 | 1 + 15 + 2 = 18 |

The weight rows are `[2, 1]` and `[1, 3]`. The input row for A must meet both rows. Matrix multiplication pairs a row of the left operand with a column of the right operand, so transpose the weights first. This particular matrix is symmetric. Accidentally dropping the transpose would still pass every numerical check on these two orders. Break the symmetry by changing the cutting cost of a bracket to four minutes. Order A then takes 21 minutes to cut, and its assembly time stays at 12.

### Quick check

With the original costs, how many minutes does assembly take for an order of three panels and two brackets?

> Use only the assembly row and charge setup once.

**11** minutes. Three panels contribute 3 minutes and two brackets contribute 6. The final 2 minutes belong to the whole order.

## Explain each column of the lab output

The lab uses a rectangular weight matrix to make orientation visible. Inputs have two features and the weight matrix has three rows. In `x @ w.T` the two inner dimensions are both 2. Each of the two examples now receives three scores. The first two rows of weights pick out one input coordinate each, which lets you check the orientation immediately.

The third row instead computes twice the first coordinate minus the second. Its bias shifts every score in that column up by one. Look at the difference between the two output rows. The constant bias cancels when you subtract them. Comparing against `linear(x, w, b)` checks the convention used by the library, including its expectation that the original weight matrix has outputs first.

## Recover the weights by probing a layer

Treat a layer as a sealed instrument with accessible inputs and outputs. Query it at zero and at each coordinate vector. Predict which measurement gives the bias and where the first column of the weights will appear.

```python
import torch
from torch.nn.functional import linear

weights = torch.tensor([[2., 4.], [1., 3.], [-1., 2.]])
offset = torch.tensor([5., 2., 0.])
probes = torch.cat([torch.zeros(1, 2), torch.eye(2)])
observed = linear(probes, weights, offset)
recovered = (observed[1:] - observed[0]).T
print(observed.tolist())
torch.testing.assert_close(observed[0], offset)
torch.testing.assert_close(recovered, weights)
```

The observations are `[5, 2, 0]`, `[7, 3, −1]` and `[9, 5, 2]`. Subtracting the first row removes the setup cost. Each remaining probe activates exactly one feature, exposing its contribution to every output. A nonlinear activation such as a clamp could hide negative values and break this reconstruction. Test the recovered rule on an input outside the probe set.

## Redesign the input units

A model takes two features, elapsed seconds and distance in meters. Its score is `0.5 × seconds − 2 × meters + 7`. A new sensor reports elapsed minutes and distance in centimeters. Derive a replacement weight row and bias that preserve every score. Give a numerical test that would expose a conversion in the wrong direction.

> Express the old measurements in terms of the new readings, then substitute them into the equation.

### Worked solution

Seconds equal 60 times minutes and meters equal centimeters divided by 100. Substitution gives the weight row `[30, −0.02]` with bias 7. For two minutes and 300 centimeters, both versions give `60 − 6 + 7 = 61`. An all-zero test would verify only the bias. To diagnose each scale independently, follow it with two probes that change one measurement at a time. Save the units and feature order alongside the trained parameters so the same contract survives deployment.
