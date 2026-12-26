# Why do transposes appear in backpropagation?

A scalar engine can differentiate a neural layer by visiting every multiply and add. A matrix implementation groups thousands of these small contributions into a handful of operations. Deriving the grouped expressions once helps you recognize when a transpose or a reduction is doing essential work.

Use row-vector examples. Let `X` have shape `[B, I]`, weights `W` have shape `[I, O]` and bias `b` have shape `[O]`. The preactivation is `Z = XW + b`. Apply tanh element by element to get `A`. For a target `T` of the same shape, the mean squared error divides the sum of squared differences by `B × O`.

Call the derivative with respect to `Z` the matrix `D`. The chain rule gives `D = 2(A − T) ⊙ (1 − A²) / (BO)`, where `⊙` means elementwise multiplication. Each row now carries the sensitivity of every output preactivation for one example. The remaining task is to route these sensitivities to the operands of the affine map.

## Accumulate a weight gradient one row at a time

Choose two input features, one output, weights `[1, −1]` as a column and zero bias. The examples are `[1, 1]` and `[2, 2]`. Each dot product is zero, so tanh outputs zero and has derivative one. Use targets 1 and −2.

| Row | Input | Target | D | Contribution to weight gradient |
| --- | --- | --- | --- | --- |
| 0 | 1, 1 | 1 | −1 | −1, −1 |
| 1 | 2, 2 | −2 | 2 | 4, 4 |

The factor two from the square cancels the two-element mean. Summing the last column gives weight derivatives `[3, 3]`. The shared bias receives `−1 + 2 = 1`. For the first input row, multiply its sensitivity −1 by the weight row `[1, −1]` to get `[−1, 1]`. These input derivatives stay separate because each example has its own input coordinates.

### Quick check

Keep both inputs fixed and change the second target from −2 to −3. What is the new derivative with respect to the shared bias?

> Both preactivations still equal zero. Sum the two new entries of D.

**2**. The first entry remains −1. The second becomes 3, so increasing the bias locally increases the loss.

## Recover all three expressions in the lab

For a particular weight `W[i, o]`, every example contributes `X[b, i] × D[b, o]`. Summing over the batch is the matrix multiplication `X.T @ D`. Its shape is `[I, O]`. For an input `X[b, i]`, sum contributions across outputs, giving `D @ W.T` with shape `[B, I]`. Bias broadcasting in the forward pass becomes `D.sum(0)` in reverse.

The program uses three examples and two outputs, so `a.numel()` is six. Its manual expressions run inside `no_grad()` to keep the verification calculation separate. `torch.autograd.grad` retrieves derivatives of the original loss for all three inputs. The recorded maximum absolute discrepancies are near the last few digits of float32 precision. A consistent factor of two would instead suggest a missing derivative or a denominator error.

## Isolate saturation before matrix multiplication

Set two scalar preactivations to zero and four. Give the final activations identical upstream sensitivities. Predict the ratio of gradient magnitudes that reaches the preactivations.

```python
import torch

z = torch.tensor([0., 4.], dtype=torch.float64, requires_grad=True)
a = z.tanh()
upstream = torch.ones_like(a)
gradient, = torch.autograd.grad(a, z, grad_outputs=upstream)
manual = 1 - a.detach().square()
print(a.tolist(), gradient.tolist())
torch.testing.assert_close(gradient, manual)
assert gradient[0] == 1 and 0 < gradient[1] < .002
```

The second derivative component is about 0.00134. Equal signals arriving from the next layer turn into very different sensitivities because tanh is nearly flat at four. Across multiple layers these factors can repeatedly attenuate a signal. Inspect preactivation distributions as well as gradient norms when a network trains slowly.

## Change the reduction without changing the forward layer

A collaborator computes the sum of squared errors within each example, then averages those sums across the batch. You averaged all entries. For three examples and four outputs, determine the factor relating all three derivative tensors. What happens if every example has a different number of valid output coordinates?

> Compare the denominator multiplying the same total squared error. With missing outputs, decide whether examples or individual coordinates should carry equal weight.

### Worked solution

The collaborator divides by three and your original calculation divides by twelve. Their objective and each derivative are four times yours. With masks, averaging all valid coordinates weights an example in proportion to its valid count. Averaging each row’s own valid mean and then averaging rows gives each nonempty example one vote. Write the desired objective explicitly, set invalid contributions in D to zero and use the corresponding row or global denominator before forming any matrix product.
