# Three experiments in the browser

Start by [training a classifier](https://dmoliveira.github.io/pytorch-atlas/#live/train). The browser computes every update from the training data. You can check its hand-written backward pass against PyTorch autograd.

## Studio 1 · Watch a boundary form

[![Trained spiral classifier, with a raised orange region for class 1, a blue valley for class 0 and separate learning curves](artwork/spirals.png)](https://dmoliveira.github.io/pytorch-atlas/#live/train/spirals,12,0.1,0.001,250,3d,-33,train)

[Open this exact view at step 250](https://dmoliveira.github.io/pytorch-atlas/#live/train/spirals,12,0.1,0.001,250,3d,-33,train). Try a prediction first. If you double the number of steps, will you classify any more validation points correctly?

1. Switch to 2D and choose Validation points. The solid contour is the 50% probability threshold. The dashed line shows a separate logistic regression fit on the same training examples. Change the point overlay without changing the fit.
2. Press **To 500**. Compare the validation loss and the number of correct predictions. Inspect a point near the boundary, then lift the surface into 3D. What quantity is the height?
3. Reset. Open **Inspect the next update**. Compute the next value of the first weight, then press **Single step**. Check your calculation.
4. Select a different model width. Explain what the reset preserves and what changes. Download a run log, then share the link with a partner and compare results at the same step.

<details>
<summary>Worked comparison and reference results</summary>

For the 12-unit spiral classifier, the validation loss decreases from 0.0654 to 0.0413 between steps 250 and 500. The number correct remains 127 of 128. The loss responds to the size of the scores even when the predicted class stays the same. The surface height is the predicted probability of class 1.

At 500 full-batch steps, using learning rate 0.1, momentum 0.9 and weight decay 0.001, these were the recorded numbers correct on 128 validation examples per dataset.

| Dataset | Linear | 4 hidden | 12 hidden | 32 hidden |
| --- | ---: | ---: | ---: | ---: |
| Two moons | 113 | 127 | 127 | 127 |
| Nested rings | 65 | 122 | 127 | 127 |
| Noisy XOR | 61 | 126 | 126 | 126 |
| Twin spirals | 97 | 126 | 127 | 127 |

All models for one dataset use identical training and validation rows. Each architecture starts from its own fixed weights. No trials across additional random seeds are implied. Keep an untouched test set for any final claim.

</details>

### Derive one gradient

Let `h = tanh(Wx + b)` and `z = vᵀh + c`. For a batch of N rows, the contribution of a single row to the mean binary cross-entropy gradient with respect to z is `d = (sigmoid(z) − y) / N`. The output weight gradient contribution is `d h`. To pass through tanh, multiply `d v` elementwise by `1 − h²`, then form the outer product with x. Sum across rows. The [manual backward pass](docs/training.js) applies decay and momentum after this sum.

```bash
python examples/decision_surface.py --data spirals --width 12 --steps 250 --rate 0.1 --decay 0.001
node tests/training.js

# Regenerate four datasets and check sixteen fresh autograd runs
python examples/decision_surface.py --reference runs/boundaries
node tests/training.js runs/boundaries
```

The normal Python command uses the same [inputs, split and initial parameters](docs/surfaces.json) as the browser. The reference command regenerates them from fixed seeds. Use a new folder each time. Consult the [CS231n spiral case study](https://cs231n.github.io/neural-networks-case-study/), [TensorFlow Playground](https://playground.tensorflow.org/) and [PyTorch’s SGD update](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html).

## Two trained models

Try [a digit classifier](https://dmoliveira.github.io/pytorch-atlas/#live/digits) or [a character GPT](https://dmoliveira.github.io/pytorch-atlas/#live/language). Both run on the device reading this page. PyTorch trained the models. The browser evaluates their learned parameters using ordinary JavaScript. Inspect [the forward passes](docs/inference.js) beside the Python models as you go.

## Studio 2 · Move a handwritten 7

**Question** — Can a single pixel of translation flip the prediction even when the digit is easy for you to read?

1. Open [Draw a digit](https://dmoliveira.github.io/pytorch-atlas/#live/digits). Start with sample 2, seed 17 and both shifts at zero. Before moving anything, decide which class you expect to gain probability when the ink moves right.
2. Increase horizontal shift by one. Record the two top predictions and their probabilities. Use Center to restore the input. Repeat with a vertical shift.
3. Change only the seed. Repeat for 31 and 53, keeping each pair together. Check the [full 450-image study](https://dmoliveira.github.io/pytorch-atlas/#study/digits) before making claims about accuracy.
4. Clear the input. Draw a new digit by dragging, or move between pixels using the arrow keys and toggle a pixel with Space. Try erasing one side of a loop. What happens when the input is entirely blank?

<details>
<summary>Compare with the checkpoint</summary>

| Training | Shift | Score for 1 | Score for 7 | Winner |
| --- | --- | ---: | ---: | ---: |
| Original | None | 4.70% | 92.06% | 7 |
| Original | Right one | 42.80% | 37.85% | 1 |
| Augmented | None | 12.97% | 51.09% | 7 |
| Augmented | Right one | 2.15% | 43.96% | 7 |

The original model switches from 7 to 1. The other still chooses 7 even though its score is below half. The ten softmax scores sum to one. A winning class only has to beat the other nine individually.

A blank image still receives ten scores. Neither network has an “unknown” class. The models saw library digits during training. Your handwriting and vertical translations can differ from that distribution.

</details>

### Trace the shapes

The channel stack displays activations immediately after each tanh. Positive values are orange and negative values are blue. Pick a channel, rotate the view, then use **Read the values** to inspect the unprojected map.

| Operation | Output for one image | Learned parameters |
| --- | --- | ---: |
| Input | 1 × 8 × 8 | 0 |
| 3 × 3 convolution, padded, then tanh | 6 × 8 × 8 | 6 × (9 + 1) = 60 |
| Average pool | 6 × 4 × 4 | 0 |
| 3 × 3 convolution, padded, then tanh | 16 × 4 × 4 | 16 × (6 × 9 + 1) = 880 |
| Average pool and flatten | 64 | 0 |
| Dense layer and tanh | 32 | 32 × (64 + 1) = 2,080 |
| Class scores | 10 | 10 × (32 + 1) = 330 |

Each network has 3,350 parameters. Compare the channels within a network. Two training runs can use different channel orders. The first operation uses the [PyTorch convolution convention](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html), with no kernel reversal. The [filter lab](https://dmoliveira.github.io/pytorch-atlas/#lesson/kernels) shows one patch at a time.

**Extension** — Add a held-out set of hand-drawn samples with consent. Before collecting them, specify how many writers, what classes and how you will group the split by writer. Report how often the models disagree and how often either model is correct among those disagreements.

## Studio 3 · A confident mistake

**Question** — Will a change of location alter the call of the same red owl?

1. Open [Inside a small GPT](https://dmoliveira.github.io/pytorch-atlas/#live/language). Keep Most likely and temperature 1. Read the top five characters before pressing **Next character**. Finish the line.
2. Change the example from the bridge to the oak. Before generation, select block 2, head 2, and the last query row. Record the position of the largest attention weight. Compare it with the bridge prompt.
3. Choose the character you expected, even if it is the second or third candidate. Let the network complete the line from that new prefix. Explain which parts you chose and which the model generated.
4. Select Start a sentence and Sample. Restart at temperatures 0.5, 1 and 2. The sample sequence starts at seed 17 after every restart. Compare with Most likely at the same temperatures.

<details>
<summary>Worked comparison</summary>

The model has seen owls and red objects separately. No training sentence paired red with owl, regardless of location.

| Prompt ending in a space | First character at temperature 1 | Most likely completion |
| --- | --- | --- |
| by the bridge, a red owl calls | h · 99.82% | hoot hoot. |
| by the oak, a red owl calls | m · 95.69% | meow meow. |

The first decision is already wrong at the oak. For the final space, block 2 head 2 puts its largest weight on key 23 for the bridge (82.75%) and key 6 for the oak (51.49%). The first key is the “w” in “owl”. The second is the “e” in “the”. The start marker is position 0. Compare characters along with indices because “oak” is shorter than “bridge”. A single attention row cannot establish a causal explanation. Other heads, value vectors, feed-forward layers and residual paths all matter.

Temperature divides each eligible logit by the same positive number before softmax. It preserves ordering. For the bridge, the score for “h” falls from 99.82% at temperature 1 to 85.54% at temperature 2. The greedy character stays “h”. Sampling can produce a different character.

</details>

### Trace one step

The decoder uses a 30-symbol vocabulary, 64 learned positions and two blocks. Each block splits a width of 48 across four heads. At a prefix length of 32 including the start symbol, one new query per head sees 32 keys of width 12. The implementation uses the [scaled dot product](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html). Masked future keys never enter the sum.

The [reference model](examples/character_gpt.py) evaluates whole prefixes. [The JavaScript decoder](docs/inference.js) appends one key and one value for each new token at each layer. Its previous states remain valid because all earlier positions are causal. Try the [cache exercise](https://dmoliveira.github.io/pytorch-atlas/#lesson/kv_cache).

**Calculation** — At 32 positions there are 2 blocks × 2 arrays × 4 heads × 32 positions × 12 numbers = 6,144 cached scalars. At eight bytes per JavaScript float64 number, this amounts to 48 KiB of numeric key/value storage. This omits array overhead, weights, retained queries’ display rows and the model’s other intermediate values.

**Extension** — Compare other locations using [all 36 held-out combinations](https://dmoliveira.github.io/pytorch-atlas/#study/language). Write a rule that looks up the animal immediately before “calls”. How does the rule perform when the template changes? Define a new validation grammar before modifying the model.

## Rebuild and verify both studies

Use the [Python setup](README.md#-run-your-first-lab) and Node 24 or newer. The numerical checks use the Node standard library.

```bash
# Verify the published weights without retraining
node tests/models.js

# Train everything on CPU and verify the newly exported models
python examples/export_models.py runs/browser
node tests/models.js runs/browser
```

Choose a new output directory for each run. Training results can vary with software and hardware. The second check uses the Python outputs from your new run. It does not require a new model to reproduce every decision made by this particular checkpoint.

[The exporter](examples/export_models.py) stores parameter names, offsets in floats and shapes in JSON. Each compact binary contains only little-endian float32 values in contiguous row-major order. The six CNNs occupy 80,400 bytes together. The GPT occupies 213,240 bytes. The browser fetches only the requested model family and its study report.

[The test](tests/models.js) compares all ten logits for 216 image cases, one feature map per network, the next-token logits for all 36 prompts, attention weights in both blocks for the first prompt, and every greedy completion against PyTorch. It also checks that the probability rows sum to one and contain no entries from the future.

These examples draw on [Andrej Karpathy’s teaching materials](https://karpathy.ai/zero-to-hero.html), [ConvNetJS](https://cs.stanford.edu/people/karpathy/convnetjs/), [LeCun and colleagues’ document recognition work](https://bottou.org/papers/lecun-98h) and [Attention Is All You Need](https://arxiv.org/abs/1706.03762). The small training sets and the original code are specific to this course. The digit images are a subset of the [UCI Optical Recognition of Handwritten Digits dataset](https://doi.org/10.24432/C50P49) by Alpaydin and Kaynak, distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
