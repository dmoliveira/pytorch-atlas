# Why did two predictions disagree on the same input?

A team freezes an image model for a demo. They wrap the prediction in an inference context to save memory. The same image still receives different scores on consecutive calls. Before looking for random input corruption, examine two independent choices in the program. Which behavior should each module use? Should PyTorch record the operations for differentiation?

Calling `model.train()` or `model.eval()` changes the training flag recursively on the module tree. Certain layers read this flag. Dropout randomly discards activations while training. A typical batch normalization layer estimates statistics from its training batches and uses stored statistics during evaluation. Ordinary linear layers use the same affine rule in either mode.

Gradient recording is controlled separately. Under ordinary gradient tracking you can evaluate a trained network and still differentiate a score with respect to the input. This is useful when studying which pixels affect a prediction. `torch.inference_mode()` is designed for computations that will stay out of autograd. Place the model in evaluation mode as well when you want its evaluation behavior.

## Account for dropout’s scale factor

Take a single activation of 6 and a dropout probability of 0.25. Training keeps the value with probability 0.75. To compensate for occasional zeros, a surviving activation is divided by the keep probability.

| Training outcome | Probability | Returned value | Weighted contribution |
| --- | --- | --- | --- |
| Dropped | 0.25 | 0 | 0 |
| Retained | 0.75 | 8 | 6 |

The expected output is 6. One pass produces either 0 or 8. Over a finite collection of independent trials the mean can differ from 6. The second moment is `0.75 × 8² = 48`, so the variance is `48 − 6² = 12`. Evaluation dropout passes the original 6 through unchanged.

Preserving the expected activation at one layer does not generally preserve the expected result of a whole nonlinear network. A later square operation would average 48 during these training passes and return 36 on the evaluation value. This is one reason to measure validation performance with the intended evaluation behavior.

### Quick check

With a dropout probability of 0.6, what value is returned when an input activation of 10 survives a training pass?

> Divide by the probability of keeping a value. The probability of keeping and the probability of dropping sum to one.

**25**. The keep probability is 0.4. An output of 25 on 40 percent of trials preserves the original mean of 10.

## Interpret every line of the repeated prediction

The example creates a dropout module in its default training mode. It seeds the random generator once, then calls the module twice inside `inference_mode`. The two calls consume successive draws. A seed lets you reproduce a sequence under matching conditions. It does not restart that sequence at every forward pass.

The printed training vectors contain zeros and twos because each input is one and the layer drops half in expectation. `model.eval()` changes subsequent calls to the identity. The assertion compares the whole returned vector with the input. Avoid asserting that two training calls must always differ, since identical random masks remain possible on a small vector.

## Differentiate through an evaluation model

Construct a known linear score behind a dropout layer. Put the module in evaluation mode and inspect the sensitivity to its two inputs. Then keep the module flag fixed and switch only the gradient context.

```python
import torch
from torch import nn

net = nn.Sequential(nn.Dropout(0.5), nn.Linear(2, 1, bias=False))
with torch.no_grad():
    net[1].weight.copy_(torch.tensor([[2., -3.]]))
net.eval()
x = torch.tensor([[4., 1.]], requires_grad=True)
score = net(x)
score.backward()
with torch.inference_mode():
    prediction = net(x)
print(score.item(), x.grad.tolist(), prediction.requires_grad)
assert score.item() == prediction.item() == 5
torch.testing.assert_close(x.grad, net[1].weight)
assert not prediction.requires_grad
```

Both calls return 5. The first also reveals a derivative of 2 for the first feature and −3 for the second. The second produces a tensor without a recorded gradient path. If you need to compute sensitivities later, repeat the forward calculation with gradient tracking enabled.

## Restore training after validation

A training script runs validation after each epoch using `model.eval()` and `torch.no_grad()`. In the next epoch the optimizer still changes weights, yet dropout stays inactive. Explain the failure and write a mode-restoration plan for a network whose modules normally switch modes together.

> Leaving a context manager restores the context’s setting. Which state lives on the model object?

### Worked solution

The gradient context ends when execution leaves the block. The module remains in evaluation mode until changed. Save `was_training = model.training` before validation and restore `model.train(was_training)` in a `finally` block so an exception cannot strand the model. For a model with intentionally frozen normalization layers, preserve their individual flags or reapply the training policy. Include a test that inspects the first dropout layer at the start of the next epoch.
