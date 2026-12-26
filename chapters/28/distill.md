# What can a smaller model learn from the classes that lost?

A classifier sees a small animal in poor light. Its top prediction is a fox, followed by a dog and then a truck. A training label containing just the winning index gives the same instruction whether dog was a close second or an implausible alternative. A teacher’s whole distribution can convey something about which mistakes are understandable.

Knowledge distillation trains a student using the outputs of another model. The teacher can be an expensive ensemble evaluated offline. The student can then be deployed on its own. The aim is often to retain useful behavior within a smaller compute or memory budget. Whether that happens depends on the examples used to transfer knowledge and the capacity of the student.

Temperature `T` divides the logits before softmax. Positive temperatures preserve their order. A higher temperature narrows the gaps in the exponent, exposing more of the relative probabilities of the losing classes. At very high temperature all probabilities approach uniform and their differences become small.

## Reveal the runner-up with one division

Take teacher logits `[7, 3, 0]`. Compute the softmax stably by subtracting the largest logit before dividing by temperature. For `T = 3` the unnormalized weights are `[1, exp(−4/3), exp(−7/3)]`. Dividing by their sum produces the last row below.

| Temperature | Fox | Dog | Truck |
| --- | --- | --- | --- |
| 1 | 0.9811 | 0.0180 | 0.0009 |
| 2 | 0.8580 | 0.1161 | 0.0259 |
| 3 | 0.7350 | 0.1937 | 0.0713 |

The ratio of dog to truck probability is `exp((3 − 0) / T)`. At temperature three the dog still receives about 2.72 times the probability of the truck. Uniform label smoothing would usually give the losing classes equal shares of the smoothing mass. This example preserves a teacher-specific distinction.

### Quick check

A teacher has logits `[8, 5, 2]`. At temperature three, what is the natural logarithm of the ratio of the first class probability to the last?

> The shared softmax denominator cancels. Divide the logit difference by the temperature.

**2**. The ratio is `exp((8 − 2) / 3)` and its natural logarithm is two.

## Follow the two supervision signals in the lab

The four rows of `teacher` stand in for a model whose logits were saved in advance. The student is a single linear layer mapping two inputs to three classes. The KL function receives student log probabilities first and teacher probabilities second. With `reduction="batchmean"` it sums the class terms and divides by the number of examples.

For a single row the gradient of the unscaled KL with respect to a student logit is the probability difference divided by temperature. At high temperature that difference also tends to shrink roughly as `1 / T`. Multiplying by `T²` compensates for this scale change approximately.

The hard term uses the teacher’s argmax at ordinary temperature. The reported agreement reaches four out of four by step 50 while the scaled KL continues to fall from 0.277 to 0.057. These four training examples measure imitation. A separate labeled evaluation is needed to establish task accuracy.

## Isolate a correction that hard labels cannot specify

Give two teachers the same winner and opposite runner-up preferences. Start a student with equal logits. Compare the directions of their soft gradients while holding the hard gradient fixed.

```python
import torch
from torch.nn import functional as F

teachers = torch.tensor([[5., 3., 0.], [5., 0., 3.]])
student = torch.zeros_like(teachers, requires_grad=True)
q = (teachers / 2).softmax(1)
soft = F.kl_div((student / 2).log_softmax(1), q, reduction="batchmean") * 4
hard = F.cross_entropy(student, teachers.argmax(1))
gs, = torch.autograd.grad(soft, student)
gh, = torch.autograd.grad(hard, student)
print(gs, gh)
torch.testing.assert_close(gh[0], gh[1])
torch.testing.assert_close(gs[0], gs[1, [0, 2, 1]])
assert gs[0, 1] < gs[0, 2]
```

Gradient descent subtracts the gradient. The smaller derivative for the second class in row zero favors that class relative to the third. Swapping the losing logits reverses this preference while leaving the hard objective unchanged.

## Evaluate a student that beats its teacher

On 100 independently labeled examples, teacher and student agree on 90 and both are correct on 82 of those. On the ten disagreements the teacher alone is correct twice and the student alone six times. Calculate each accuracy and explain what an agreement score would hide.

> Separate the shared successes from the exclusive successes. Several classes allow both models to be wrong in different ways.

### Worked solution

Teacher accuracy is 84 percent and student accuracy is 88 percent. Agreement is 90 percent. They share eight errors and make two different wrong predictions on the remaining disagreements. A single small test set leaves substantial uncertainty about a four-point gain. Examine paired disagreements and subgroup errors on additional held-out data, and measure the student’s latency and memory on the intended hardware.
