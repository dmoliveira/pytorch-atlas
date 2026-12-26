# Can we train a network by following the derivatives ourselves?

The four XOR examples fit in memory at once. That makes them a useful test bench for a complete training loop built without automatic differentiation. Every parameter update can be traced to one of four rows. A loss that falls establishes that the model found a useful direction. A numerical check of each derivative gives stronger evidence that the implementation follows the intended objective.

Use a hidden layer `H = tanh(XW + b)` followed by logits `Z = HV + c`. The sigmoid of a logit is the predicted probability of one. Binary cross-entropy for target `y` and probability `p` is `−y log(p) − (1 − y) log(1 − p)`. Differentiating through the sigmoid simplifies the derivative with respect to one logit to `p − y`. An average over examples adds a factor of one over batch size.

That simple residual drives both layers. The output weights see the hidden features that produced each logit. The hidden units receive the residual routed back through the output weights, then scaled by the slope of tanh at their own activations.

## Work through the first update of a tiny head

Freeze a one-coordinate hidden representation for four examples. Let the hidden features be `[−1, 1, 1, −1]` and the labels be `[0, 1, 1, 0]`. Start a scalar output weight and bias at zero. Every logit is zero and every probability is 0.5.

| Row | Hidden value | Label | Mean-loss logit derivative | Weight contribution |
| --- | --- | --- | --- | --- |
| 0 | −1 | 0 | 0.125 | −0.125 |
| 1 | 1 | 1 | −0.125 | −0.125 |
| 2 | 1 | 1 | −0.125 | −0.125 |
| 3 | −1 | 0 | 0.125 | −0.125 |

The bias gradient sums to zero because the labels balance. The weight gradient sums to −0.5 because hidden feature signs align with the labels. At a rate of 0.5 the new weight is 0.25. Its positive examples now get positive logits and both negative examples get negative logits. Accuracy reaches one on these rows, but confidence is still low.

### Quick check

Repeat that first update from zero with a learning rate of 0.2. What is the new output weight?

> Subtract the rate times the full weight derivative, after combining all four contributions.

**0.1**. The derivative is −0.5, so the update raises the weight. The balanced bias remains zero.

## Translate the chain rule into four tensor updates

The lab learns six hidden coordinates from the raw two-bit inputs. `d` has shape `[4, 1]` and already includes the mean reduction. Multiplying by `v.T` sends a separate sensitivity to each hidden unit. Multiplication by `1 − h²` accounts for the tanh derivative. Passing these sensitivities through `x.T` produces a two-by-six gradient for the first weight matrix.

The tuple `grads` is computed in full before the first parameter is modified. This detail keeps every derivative evaluated at one consistent forward pass. Updating the output weights before computing the hidden gradient would feed the new weights into an old calculation. The loop prints steps 0, 50 and 500 and exits before a 501st update. In the recorded run the loss falls from about 1.12 to 0.0085.

## Test why hidden weights can get a zero gradient

Give two hidden activations different values but initialize every output weight to zero. Compare the derivative for the output layer with the one returned to the hidden coordinates on the first pass.

```python
import torch

h = torch.tensor([[-.5], [.5]], requires_grad=True)
v = torch.zeros(1, 1, requires_grad=True)
y = torch.tensor([[0.], [1.]])
logits = h @ v
loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
dh, dv = torch.autograd.grad(loss, (h, v))
print(dh.tolist(), dv.item())
assert dh.count_nonzero() == 0 and dv.item() == -.25
v_new = v.detach() - .5 * dv
assert v_new.item() == .125
```

The hidden derivative contains the old output weight, so it vanishes. The head still sees useful features and moves. On the next forward pass the output weight can transmit a signal back into the body. A zero gradient in one layer on the first step alone does not prove that training will remain stuck.

## Audit a learning curve that looks correct

A student divides `d` by the batch size and accidentally divides all four final gradients by that size again. Training still reaches perfect XOR accuracy after enough updates. Explain the effective learning rate with four examples and design a comparison that catches the mistake immediately.

> Compare one update at identical parameters and inputs. Keep the optimizer as plain gradient descent.

### Worked solution

The extra division shrinks every gradient by four. A nominal rate of 0.5 acts like 0.125 under this fixed batch size. Final accuracy may conceal the difference. Build identical parameter copies, differentiate the same mean loss with autograd on one copy and compare all four tensors before either update. Repeat after doubling the batch by duplicating each example. Correct mean-loss parameter gradients stay unchanged, while the accidental extra division halves them again.
