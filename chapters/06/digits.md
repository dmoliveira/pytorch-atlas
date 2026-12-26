# What does a digit recognizer spend its parameters on?

A handwritten three can shift by a pixel, grow a thicker loop or lose a stroke. A fully connected classifier assigns an independent coefficient to every pixel for every class. A convolutional network first searches for local patterns using shared filters, then combines their responses. Whether this helps depends on how the images vary and where the model keeps spatial information.

Think of a feature map as a grid of responses to one filter. A positive response after ReLU says a local weighted combination exceeded its threshold. Max pooling keeps the strongest response in a small neighborhood. It reduces the number of positions and can make small movements less important, although crossing a pooling boundary can still change the result abruptly.

Two separate budgets matter. Parameters are learned quantities stored in the model. Activations are values produced for a particular input, many of which training may need for backward computation. Counting both is a practical way to catch a classifier wired to the wrong image size.

## Account for a miniature image classifier

Start with one grayscale image of size 12 by 12. Use four three-by-three filters with one pixel of padding, unit stride and a bias per filter. Follow with ReLU, two-by-two max pooling at stride two and a dense layer predicting five classes.

| Stage | Shape per image | Activations | Learned scalars |
| --- | --- | --- | --- |
| Input | 1 × 12 × 12 | 144 | 0 |
| Convolution | 4 × 12 × 12 | 576 | 40 |
| Pool after ReLU | 4 × 6 × 6 | 144 | 0 |
| Classifier | 5 | 5 | 725 |

Each filter needs nine weights and a bias, independent of the number of positions. The classifier consumes `4 × 6 × 6 = 144` features. Five outputs each require 144 weights and one bias. Together the model has 765 learned scalars. Most live in the final projection. A seemingly small change to the input resolution can therefore have a large effect on storage if you keep a flattened classifier.

### Quick check

Keep the feature extractor and replace five output classes with seven. How many learned scalars does the new classifier alone contain?

> Each output needs its own 144 weights and one bias.

**1015**. Seven rows of 145 scalars are required. The convolutional filters remain unchanged.

## Trace the eight-by-eight training run

The digits dataset stores gray levels from zero through sixteen. Dividing by 16 converts them to a convenient input range. The singleton axis in `[:, None]` marks the one channel. Stratifying the index split helps preserve digit frequencies. Training batches sample only the fitting indices, with a fresh permutation each epoch.

The eight filters produce eight maps at the original resolution. Pooling leaves four by four per channel. Flattening therefore supplies 128 inputs to each of ten logits. The network contains `8 × 10 + 10 × 129 = 1370` parameters. Cross-entropy receives raw logits and integer labels. At evaluation, `argmax(1)` chooses the largest score for each image.

The recorded run gets about 94.7 percent correct. In the confusion matrix, row 9 has four entries under predicted 3. Inspect those images before changing the model. A class-specific error can come from handwriting, cropping or ambiguous labels. Overall accuracy gives no explanation for the confusion.

## Test the limits of pooling with one bright pixel

Move an isolated response one position at a time. A two-by-two pooling grid will erase some motion and expose other motion. Predict when the pooled output first changes.

```python
import torch
from torch.nn.functional import max_pool2d

images = torch.zeros(3, 1, 4, 4)
images[torch.arange(3), 0, 1, torch.arange(3)] = 1
pooled = max_pool2d(images, 2).flatten(1)
print(pooled.tolist())
assert torch.equal(pooled[0], pooled[1])
assert not torch.equal(pooled[1], pooled[2])
assert pooled.sum(1).tolist() == [1., 1., 1.]
```

The first two pixels occupy the top-left pool. Moving to column two places the maximum in the top-right pool. The global sum stays one throughout. A dense classifier can distinguish the two locations. A global average over the same pooled maps would drop that information, which may help or hurt depending on the task.

## Compare two recognition systems on the same images

Two models are evaluated on 100 digits. Model A gets 92 correct and model B gets 94. They agree on 90 correct predictions. Count the cases only A gets right, only B gets right and both miss. Which images would you show in an error review?

> Partition the examples into four disjoint groups. Start with the shared successes.

### Worked solution

A alone gets two correct and B alone gets four. Their union covers 96 examples, leaving four failures shared by both. Examine all six disagreements to see what the replacement gains and loses. Then inspect the four shared errors for systematic problems such as missing strokes or uncertain annotations. A two-point difference from this sample deserves a paired uncertainty estimate and confirmation on new handwriting before claiming a dependable improvement.
