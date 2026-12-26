# When is a saved model really the same model?

An engineering team trains a two-feature predictor on Friday. On Monday a new process must reproduce its predictions. A second process should continue training from the same point. Those two jobs need different evidence. Matching a prediction demonstrates part of the forward calculation. Matching the next training step also depends on the state of the optimizer and the examples it sees.

A module’s `state_dict()` maps names to parameter tensors and persistent buffers. A linear layer contributes weights and usually a bias. A batch normalization layer may contribute running statistics as buffers. The names and shapes form a contract with the architecture that will load them. Ordinary Python code defining the forward pass and the meanings of input columns live outside this mapping.

For inference, describe the architecture, preprocessing, ordered input features, output labels and version alongside the learned tensors. Include a small set of representative inputs and expected outputs. For continued training, include optimizer state, progress counters and any scheduler or gradient scaler you use. Reproducing a stochastic training trajectory can additionally require random generator states, data ordering and a compatible execution environment.

## Separate shape checks from meaning checks

Suppose a layer takes temperature in degrees and rotational speed in hundreds of rpm. Its weights are `[2, −0.5]` and its bias is 1. Use a reference observation of 20 degrees and 600 rpm.

| Input supplied | Tensor row | Predicted value |
| --- | --- | --- |
| Expected units and order | 20, 6 | 38 |
| Columns reversed | 6, 20 | 3 |
| Speed left in rpm | 20, 600 | −259 |

All three rows have shape `[1, 2]`. Every call can succeed with exactly the same parameters. The correct calculation is `2 × 20 − 0.5 × 6 + 1 = 38`. A test that begins with an already prepared tensor would miss a faulty unit conversion. Store at least one reference case that starts with a raw record.

### Quick check

The original layer gains a second output, with a separate bias for each output. How many scalar parameters must be restored for the resulting two-input layer?

> Count the entries in a two-by-two weight matrix and a two-element bias.

**6**. Each of the two output rows contains two weights. Each row has one additional bias.

## Trace the in-memory file through the lab

`BytesIO` behaves like an open binary file in memory. After saving, the cursor points past the written bytes. `seek(0)` moves it back to the beginning. Constructing another `Linear(2, 1)` creates new initial values. Loading the dictionary replaces them with the saved two weights and one bias.

The program loads onto the CPU and uses `weights_only=True` for the tensor dictionary. The final comparison applies the same test vector to both modules. A mismatch in weight dimensions should send you back to the architecture configuration. A matching shape with different outputs calls for checking preprocessing, mode and forward logic. For a more demanding comparison include a zero input, coordinate vectors and real examples spanning the expected range.

## Catch a moving best checkpoint

Suppose the validation loss reaches a new low and you keep `best = model.state_dict()` in memory until training ends. Predict whether a later in-place parameter update can change the value observed through that mapping.

```python
from copy import deepcopy
import torch

layer = torch.nn.Linear(1, 1, bias=False)
with torch.no_grad():
    layer.weight.fill_(2.)
live = layer.state_dict()
saved = deepcopy(live)
with torch.no_grad():
    layer.weight.add_(5.)
print(live["weight"].item(), saved["weight"].item())
assert live["weight"].item() == 7 and saved["weight"].item() == 2
layer.load_state_dict(saved)
assert layer(torch.tensor([[3.]])).item() == 6
```

The original mapping still refers to storage affected by the update. The deep copy preserves 2 and restores the earlier prediction of 6. Serializing immediately at the moment of improvement also captures the values then present. When memory is limited, compare the size of an extra in-memory copy with the cost of writing checkpoints.

## Explain a diverging restart

Two processes restore identical weights and see the same next batch. They use SGD with momentum 0.9, learning rate 0.1 and the update rule `v_new = 0.9v_old + gradient` followed by `w_new = w − 0.1v_new`. Both start with weight 2 and gradient 3. Only one restores the previous velocity of 4. Compute the two new weights.

> A fresh optimizer begins this example with zero velocity. Work out each velocity before updating the weight.

### Worked solution

The restored velocity becomes `0.9 × 4 + 3 = 6.6`, giving weight 1.34. The fresh optimizer uses velocity 3, giving weight 1.7. Identical pre-update predictions therefore coexist with different next steps. Add a restart test that saves immediately before a known batch, performs one uninterrupted update, then reloads and repeats that batch. Compare both model parameters and optimizer buffers within the expected numerical tolerance.
