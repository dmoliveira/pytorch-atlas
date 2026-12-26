# Why does a hidden layer help with exactly one switch?

A control panel has two switches. Its indicator should light when exactly one switch is on. The inputs are two bits and the desired output is their exclusive OR, shortened to XOR. All four cases fit on a page. Before training anything, ask whether a single threshold on a weighted sum could implement the rule.

Let the score be `a x₁ + b x₂ + c`, with a positive score meaning on. The origin must switch the light off, so `c ≤ 0`. The two positive cases require `a + c > 0` and `b + c > 0`. Adding these inequalities gives `a + b + 2c > 0`. Because `c ≤ 0`, the score `a + b + c` at the final corner must also be positive. That contradicts the required off state.

This is a limitation on what the model can represent. A different optimizer cannot remove it. A nonlinear hidden layer can change the coordinates in which the final threshold operates. We can even choose the hidden features by hand.

## Assemble the decision from two hinges

Count the active switches with `s = x₁ + x₂`. The possible sums are 0, 1 and 2. A rectified linear unit, ReLU, returns its input when positive and zero otherwise. Use two such units to construct `h₁ = ReLU(s)` and `h₂ = ReLU(s − 1)`.

| Input | Sum | First unit | Second unit | h₁ − 2h₂ |
| --- | --- | --- | --- | --- |
| 0, 0 | 0 | 0 | 0 | 0 |
| 0, 1 | 1 | 1 | 0 | 1 |
| 1, 0 | 1 | 1 | 0 | 1 |
| 1, 1 | 2 | 2 | 1 | 0 |

Between zero and one the first unit supplies a rising line. Beyond one the second unit turns on and subtracts twice the excess. The combined slope becomes −1. The resulting triangular profile peaks when exactly one switch is active. Subtract 0.5 from that profile to obtain a score with the right sign at every corner.

### Quick check

Allow fractional switch readings of 0.8 and 0.6. What is the value of the triangular profile before subtracting 0.5?

> The sum is larger than one. Both hidden units contribute.

**0.6**. The first unit contributes 1.4 and the second subtracts twice 0.4. The original four labels alone never specified how the circuit should respond to fractional values.

## Identify the roles of the three modules

The first `Linear` maps each two-value input to sixteen learned affine responses. `ReLU` selectively passes positive responses. The last linear layer combines those features into one logit for each row. A positive logit corresponds to a sigmoid probability above 0.5. Keeping the target as a column matches the output shape `[4, 1]`.

`BCEWithLogitsLoss` combines the sigmoid and binary cross-entropy calculation in a numerically stable way. The code applies a separate sigmoid only to display probabilities. The final assertion checks the signs directly. The particular trained network predicts high probabilities on the two middle rows. Its sixteen hidden units give it many ways to solve the task. The values of individual learned weights can differ across successful runs.

## Build a second exact solution

An alternative representation looks for a difference between the switches in either direction. Compare it with the sum-based construction on the training corners and at the center of the square.

```python
import torch

x = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.], [.5, .5]])
s = x.sum(1)
triangle = s.relu() - 2 * (s - 1).relu()
d = x[:, 0] - x[:, 1]
difference = d.relu() + (-d).relu()
print(triangle.tolist(), difference.tolist())
torch.testing.assert_close(triangle[:4], difference[:4])
assert triangle[-1].item() == 1 and difference[-1].item() == 0
```

At the center, the sum equals one but the difference vanishes. The two circuits agree on all observations and disagree completely between them. This ambiguity matters whenever continuous measurements are trained on a few discrete settings. Sample the region where the proposed rules separate, or encode the behavior you want through the feature design.

## Compress a network with no activation

An engineer stacks a layer with weights `W₁` and bias `b₁` and another with `W₂` and `b₂`. There is no activation between them. Derive a single equivalent layer using column vectors and explain whether adding more hidden units could solve XOR.

> Substitute the entire first affine expression into the second and collect terms involving the input.

### Worked solution

Expanding `W₂(W₁x + b₁) + b₂` gives `(W₂W₁)x + (W₂b₁ + b₂)`. The equivalent weight matrix is the product and the equivalent bias is the transformed first bias plus the second. The scalar output still defines one affine threshold. No increase in intermediate width overcomes the corner contradiction. Testing the composed layer on a random continuous batch provides a useful check on matrix orientation.
