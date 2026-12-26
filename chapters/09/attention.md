# How can one token choose information from several others?

In “the robot lifted the crate because it was heavy,” resolving “it” may depend on earlier words. A transformer can construct a different weighted combination of nearby information for each position. Self-attention produces those combinations using three learned views of the input called queries, keys and values.

A query represents the features used to search. A key represents the features available for comparison. Their dot product is a compatibility score. A value contains the information to mix into the output. All three can be computed from the same input through different projections. A position can therefore be easy to recognize by one feature while providing a different feature to its neighbors.

Divide each query-key dot product by the square root of the key width. Under a simple model of independent, centered, unit-variance coordinates, each product contributes variance one and their sum has variance equal to the width. Dividing by the square root restores a scale near one. This helps keep the softmax from becoming excessively peaked as the dimension grows. Learned features need not obey the simple statistical model exactly.

## Compute one complete attention row

Take a query `[2, 0, 0, 0]` and three keys whose first coordinates are 0, 1 and 2. Their remaining coordinates are zero. The width is four, so divide dot products by two. Use scalar values 10, 20 and 40 to keep the last operation visible.

| Key | Dot | Scaled score | Shifted exponential | Value |
| --- | --- | --- | --- | --- |
| A | 0 | 0 | 0.1353 | 10 |
| B | 2 | 1 | 0.3679 | 20 |
| C | 4 | 2 | 1.0000 | 40 |

Subtract the maximum score before exponentiating. Dividing the last three weights by their sum gives about `[0.0900, 0.2447, 0.6652]`. Multiply each by its value and add. The output is approximately `0.90 + 4.89 + 26.61 = 32.40`. This lies between the smallest and largest values because the weights are nonnegative and sum to one.

Now suppose key C comes from a future token. Causal attention excludes it before normalization. The remaining weights become about 0.269 and 0.731. The output falls to about 17.31. Simply zeroing C’s weight after softmax would leave too little total mass on A and B.

### Quick check

If only A and B are allowed and their two scores are equal, what scalar output should the head produce?

> Equal scores split the available mass evenly. Combine the values 10 and 20.

**15**. Each permitted value contributes half. Changing both scores by the same offset would preserve this result.

## Read the triangular matrix in the lab

Unpacking `torch.randn(3, 1, 1, 4, 8)` gives three tensors, each with batch one, head count one, four positions and width eight. Transposing the last two axes of the keys makes the matrix product compare every query with every key. The last two dimensions of the result are four by four.

`tril()` marks the current and previous keys as allowed. The six positions strictly above the diagonal receive negative infinity before softmax. The first query can attend only to itself, so its first weight is one. Later rows normalize separately. The check compares the hand-assembled weighted sum with PyTorch’s scaled dot-product operation in causal mode. A transposed mask or normalization over queries would generally fail this comparison.

## Test causality through a gradient

Put all compatible scores at zero so each row averages its permitted values. Differentiate the output of the second position with respect to every value in the sequence. Predict which entries can influence that output.

```python
import torch

scores = torch.zeros(4, 4)
allowed = torch.ones_like(scores, dtype=torch.bool).tril()
weights = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
values = torch.tensor([2., 6., 10., 14.], requires_grad=True)
out = weights @ values
out[1].backward()
print(out.tolist(), values.grad.tolist())
torch.testing.assert_close(out, torch.tensor([2., 4., 6., 8.]))
torch.testing.assert_close(values.grad, torch.tensor([.5, .5, 0., 0.]))
```

The derivative exposes the two equal paths into the selected output. Both future values have exactly zero influence. Here the scores are independent of the values. In a full model each input can affect queries, keys and values, so attention weights alone do not describe the entire derivative of a prediction.

## Check whether a decoder can see its answer

A teammate removes the diagonal from the causal mask to prevent cheating in next-token prediction. Inputs are `[start, A, B]` and targets are `[A, B, end]`. Explain whether the diagonal leaks the answer and what happens to the first row under the proposed change.

> Compare the input and target at the same position. Count the valid keys for the first query.

### Worked solution

The first position should see the start token while predicting A. The second sees A while predicting B. The diagonal identifies the current input, and the shift places the answer one token later. Removing the diagonal leaves the first row with no allowed keys. In the manual softmax that produces an undefined normalization. Keep the diagonal and test target alignment separately. If input and target are the same unshifted sequence, a residual connection could also carry the answer directly.
