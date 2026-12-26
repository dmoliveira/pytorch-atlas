"""Build a linear layer by hand

Each row describes a device by two measurements. Compute a score by multiplying the measurements by learned coefficients and adding a bias. Stacking three coefficient vectors produces three scores per device.

PyTorch stores Linear weights as outputs by inputs. Multiplying X by the transpose of W contracts the feature dimension. Each bias is reused across rows. With B examples, D inputs and K outputs the product takes roughly B × D × K multiply-adds.

For input [3, 4], compute the third score before and after adding the bias. Why is w transposed?

The last weight row [2, −1] gives 2 × 3 − 4 = 2. The last bias adds one, giving 3. Transposing turns the three weight rows into columns so that a batch with two features yields three scores per row.

Append a fourth output with weights [1, -1] and bias 0. Predict its values before running.

Concatenate a row to w and an element to b. The new column is [-1, -1] because both second measurements exceed the first by one.

How many trainable scalars are in Linear(2, 3) with bias?|9|6|8

Six weights plus one bias per output gives nine.

PyTorch · Linear layer shapes and weights|https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html
"""

import torch
from torch.nn.functional import linear

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
w = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, -1.0]])
b = torch.tensor([0.0, 0.0, 1.0])
scores = x @ w.T + b
print(scores)
torch.testing.assert_close(scores, linear(x, w, b))
