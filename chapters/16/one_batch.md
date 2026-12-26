# What should a network be able to memorize?

Before starting a long training run, isolate a tiny fixed set of examples and ask the model to fit it repeatedly. This diagnostic from Andrej Karpathy’s training recipe removes much of the variation caused by changing data. It gives you a short path from a suspicious output to the exact examples and parameter updates responsible for it.

Start with clean labels, fixed preprocessing and a model with enough capacity for the tiny task. Turn off random augmentation and unnecessary regularization for this test. Capture the batch after all normal input transformations, then inspect every row and target. A raw photograph can be distinct while its model input becomes identical to another after an aggressive crop or rounding operation.

Before setting a stopping criterion, work out the best performance possible from the supplied features. Identical inputs with conflicting labels force a deterministic classifier to return the same logits for those rows. Zero training loss may be mathematically impossible. That is information about the dataset and representation.

## Count label conflicts after preprocessing

A four-bit sensor code is rounded to one of three visible patterns. Six labeled rows remain. Group the rows by what the model actually sees, then count the labels within each pattern.

| Pattern | Class 0 | Class 1 | Most correct | Best probability of class 1 |
| --- | --- | --- | --- | --- |
| A | 2 | 1 | 2 | 1/3 |
| B | 0 | 2 | 2 | 1 |
| C | 1 | 0 | 1 | 0 |

At most five of six rows can be correct. Cross-entropy asks a more detailed question than accuracy. For pattern A, a predicted class-one probability `p` incurs total loss `−2 log(1 − p) − log p`. Its minimum occurs at one third. The pure patterns can approach zero loss. The best mean across the six rows approaches `(−2 log(2/3) − log(1/3)) / 6`, about 0.318 nats.

### Quick check

Add one more example of pattern A labeled class 1. How many of the seven examples can a deterministic classifier now get right at most?

> Recount the majority size within each pattern. The new observation creates a tie in A.

**5** examples. Either label wins two of the four A rows, while B and C still contribute three correct between them.

## Explain the two runs in the lab

`torch.eye(8)` gives eight distinct one-hot inputs. Alternating the labels makes four examples of each class. In the clean run every example has its own active feature. A model with sufficient capacity can fit the batch, and the recorded loss rounds to zero after 160 updates.

In the conflicting run the last input is replaced by the first while its original label remains one. The first input has label zero. The same observed vector must now support both answers. The best balanced probability on this pair is one half. The pair contributes `2 log(2) / 8`, about 0.1733, to the batch mean. The reported seven correct and remaining loss are precisely the behavior the conflict predicts.

## Detect collisions introduced by a transform

Compare a tiny table before and after rounding. Compute an accuracy ceiling by summing majority counts over groups of identical feature rows. This procedure can expose a preprocessing problem without running an optimizer.

```python
from collections import Counter, defaultdict

raw = [.12, .18, .71, .82, 1.9]
labels = [0, 1, 1, 1, 0]

def limit(features):
    counts = defaultdict(Counter)
    for value, label in zip(features, labels):
        counts[value][label] += 1
    return sum(max(row.values()) for row in counts.values())

rounded = [round(x) for x in raw]
print(rounded, limit(raw), limit(rounded))
assert limit(raw) == 5 and limit(rounded) == 4
```

The first pair collapses to zero with opposite labels. The next pair also collides but agrees on class one. A duplicate count alone cannot distinguish harmless repetition from a contradiction. This ceiling assumes a deterministic predictor that depends only on the supplied value. A small model might fall below the bound because it cannot express every mapping.

## Investigate a clean batch that still fails

A model predicts the same score on eight distinct examples for 100 steps. The labels are consistent and all parameters have finite values. Design three measurements to distinguish an input problem, a disconnected gradient path and an optimizer that never updates the intended parameters.

> Observe the input entering the first layer, the gradient after backward and the parameter change after the step.

### Worked solution

Record the first-layer inputs and verify distinct rows and sensible feature ranges. After a single backward pass inspect gradient presence and magnitude in the head and body. A missing gradient can signal an accidental detach or an unused branch. Clone representative parameters immediately before the optimizer step and measure their change afterward. Nonzero gradients with zero changes suggest a zero learning rate, an incorrect parameter group or an update too small for the stored dtype. Restore regularization and new data gradually once the fixed batch behaves as predicted.
