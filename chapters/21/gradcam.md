# Which parts of an image raised a particular score?

A classifier correctly identifies a vertical bar. It could have responded to the bar itself, its endpoints or an accidental pattern at the border. Grad-CAM builds a coarse, class-specific map from the activation maps of a convolutional layer and the sensitivity of a chosen score to those maps. It gives a hypothesis about spatial evidence that you can test with controlled changes.

Let `Aₖ` be one feature map at the selected layer and `s` the logit for the class of interest. Compute the derivative of s with respect to every position of `Aₖ`. Average those derivatives over spatial positions to obtain a channel weight `αₖ`. Form a weighted sum of the feature maps and apply ReLU to display the positive part of the combined signal.

The choice of class matters. A different score can give different weights to the same maps. The choice of layer matters too. Late activations can be semantically useful but spatially coarse. Upsampling makes the map easier to overlay on a large image without adding evidence about exactly which original pixel caused a decision.

## Derive the map for a head you can inspect

Use two feature maps, each with four positions. The classifier averages each channel and applies weights 2 and −1 with zero bias. The derivative at every position of the first map is `2 / 4 = 0.5`. The derivative at every position of the second is `−1 / 4 = −0.25`. Averaging constant gradients leaves those same channel weights.

| Position | Map A | Map B | Weighted sum | Positive heat |
| --- | --- | --- | --- | --- |
| Top left | 2 | 0 | 1 | 1 |
| Top right | 1 | 4 | −0.5 | 0 |
| Bottom left | 0 | 0 | 0 | 0 |
| Bottom right | 3 | 2 | 1 | 1 |

The signed contributions sum to 1.5, the original class score. The displayed heat sums to two because ReLU discards the negative contribution. A dark location might have little influence or might contain evidence against the class. The final positive map alone cannot distinguish those cases.

### Quick check

Keep the same classifier but increase the map to three rows and four columns. What is the derivative of the score with respect to one activation in map B, rounded to four decimal places?

> Divide the second classifier weight by the number of spatial locations. Keep its sign.

**-0.0833**. The derivative is −1 divided by 12. The spatial averaging spreads the same channel weight over more entries.

## Explain the vertical-bar result in the lab

The program creates six vertical and six horizontal bars, then trains a single convolution and linear head. Spatial averaging gives one number per channel before the classifier. The selected example `x[2:3]` contains a vertical bar at column three and retains a batch dimension. The target is its class-zero logit before softmax.

The gradient is taken with respect to feature maps at resolution eight by eight. The exact weight check compares the averaged gradients with the vertical classifier’s coefficients divided by 64. This equality follows from the particular global average and linear head. A nonlinear classifier above the maps would require a new derivation.

The recorded map peaks near column two even though the stroke lies at column three. A three-by-three filter can respond beside a feature because its receptive field includes neighboring pixels. Inspect the filter support before interpreting an offset peak as a localization error.

## Keep negative evidence visible

Reconstruct the worked map with automatic differentiation. Compute both the signed sum and the positive display, and verify which quantity recovers the target logit for this special architecture.

```python
import torch

maps = torch.tensor([[[2., 1.], [0., 3.]], [[0., 4.], [0., 2.]]],
                    requires_grad=True)
score = torch.tensor([2., -1.]) @ maps.mean((1, 2))
grad, = torch.autograd.grad(score, maps)
alpha = grad.mean((1, 2), keepdim=True)
signed = (alpha * maps).sum(0)
print(score.item(), signed.tolist(), signed.relu().sum().item())
torch.testing.assert_close(signed.sum(), score)
assert signed.relu().sum() == 2 and signed[0, 1] == -.5
```

The top-right region suppresses the score. Removing only its map entries would raise the classifier output by 0.5. Removing input pixels in that region could have a different effect because several overlapping convolutional responses would change together.

## Test an explanation against a control

An analyst removes a high-heat image patch and the class score falls. Does that observation establish that the map uniquely identifies the features the classifier uses? Design a better perturbation study.

> Compare regions of equal area and consider whether the replacement operation itself creates unusual images.

### Worked solution

Measure the change in the same pre-softmax score after replacing high-heat, low-heat and randomly selected patches of equal size. Repeat across many examples, patch sizes and replacement strategies such as local averaging. Include a control for original pixel intensity or foreground coverage. If high-heat removals consistently reduce the score more, the map has evidence of useful localization under those interventions. Correlated features, unrealistic replacements and overlapping receptive fields still limit a causal interpretation.
