# What is actually learned when only a classifier changes?

A team wants to classify bug reports into two categories. One approach starts with a language encoder and trains a small classifier over the vector representing each report. If the encoder already encodes useful distinctions, a small labeled collection might suffice. How can you verify the training machinery before downloading weights or collecting a large corpus?

Build a tiny architecture from configuration and pass synthetic token IDs through it. This checks the tensor shapes, label convention, masking and which parameters receive updates. The resulting encoder begins with random weights. Constructing a BERT-shaped model supplies the computation graph. Linguistic knowledge associated with pretrained BERT requires separately learned weights and a compatible tokenizer.

BERT uses bidirectional context, so real tokens in a completed report may attend to tokens on both sides. In the sequence-classification model, the pooled representation derived from the first token passes through dropout and a linear classifier. A conventional tokenizer supplies a special classification token at the start. In this small program we assign token roles manually to isolate the plumbing.

## Convert a pooled vector into two logits

Consider a frozen representation `h = [2, −1, 3]`. The classification head has two weight rows, one per class. An affine transformation produces two scores. Only their difference affects the two-class softmax.

| Class | Weight row | Bias | Dot product | Logit |
| --- | --- | --- | --- | --- |
| 0 | 1, 0, 0 | −1 | 2 | 1 |
| 1 | 0, 1, 1 | 1 | 2 | 3 |

Class 1 leads by two. Its probability is `1 / (1 + exp(−2))`, about 0.881. If the label is 1, cross-entropy is about 0.127. If the label is 0, the same scores incur about 2.127. The head can move the decision boundary in this three-dimensional representation. If two different reports land on exactly the same vector, a deterministic head cannot assign them different scores.

### Quick check

If the pooled vector grows to width 12 and you introduce three output classes, how many trainable scalars are in a linear head with bias?

> Each output owns an entire weight row plus one bias.

**39**. The weight matrix uses 36 values and the bias vector adds three. The frozen encoder contributes no trainable scalars under this policy.

## Locate the trainable part of the tiny model

The configuration uses a 24-entry vocabulary and one encoder layer with hidden width 16. Its two heads each work with eight coordinates. The intermediate projection expands to 32. Constructing `BertForSequenceClassification(cfg)` initializes these layers locally. `model.bert.requires_grad_(False).eval()` freezes the encoder and disables its training-mode behavior. The outer classifier’s dropout can remain active during fitting.

The two rows contain three and four nonpadding IDs. `ids.ne(0).long()` produces a keep mask with one for those real entries. The class labels are a length-two integer vector, one per sequence. The output logits have shape `[2, 2]`. Four AdamW updates change the classifier, whose two rows of sixteen weights plus one bias per row give `16 × 2 + 2 = 34` trainable scalars.

The recorded logits are near zero. The finite-value check verifies that the synthetic path runs. Two examples and four iterations cannot establish generalization. For evaluation call `model.eval()` on the complete model to disable dropout in the head as well.

## Construct two reports that a head cannot separate

Give the same fixed vector to two rows with opposite labels. Initialize a linear classifier so its class probabilities are equal. Inspect both the batch loss and the gradient at this point using plain PyTorch.

```python
import math
import torch
from torch.nn.functional import cross_entropy

features = torch.tensor([[2., -1., 3.], [2., -1., 3.]])
weight = torch.zeros(2, 3, requires_grad=True)
target = torch.tensor([0, 1])
logits = features @ weight.T
loss = cross_entropy(logits, target)
loss.backward()
print(loss.item(), weight.grad.tolist())
assert abs(loss.item() - math.log(2)) < 1e-6
torch.testing.assert_close(weight.grad, torch.zeros_like(weight))
```

Each example alone requests a nonzero update. Their feature vectors match and their opposite requests cancel. The mean loss is about 0.693. Predicting higher probability for either class improves one example while hurting the other. Inspect duplicate inputs, token truncation and pooled representations before increasing the number of training epochs.

## Separate pretraining from architectural effects

You now have labeled bug reports from several repositories. Design an experiment to determine whether pretrained features help on a new repository. Include a random-encoder control and one check against leakage.

> Keep the head, tokenizer, evaluation rows and tuning budget comparable. Decide what counts as a repeated report.

### Worked solution

Hold out complete repositories and group near-duplicate issue templates so copies cannot cross the split unnoticed. Compare a frozen pretrained encoder and a randomly initialized encoder of the same architecture using the same tokenization, pooling rule and head-training procedure. Include a majority-class or simple text baseline. Estimate variation across several seeds and report per-class recall as well as an aggregate metric. A third condition can unfreeze the last encoder layer to measure adaptation separately. Document any overlap you can establish between evaluation reports and the pretraining corpus.
