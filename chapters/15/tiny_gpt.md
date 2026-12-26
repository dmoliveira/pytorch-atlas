# How can a perfect solution still have a loss near 0.52?

In a language model, some next tokens are predictable from earlier context and others remain uncertain. A declining average loss can hide which positions the model has solved. A miniature decoder trained on all four-bit strings gives us a way to calculate exactly how much information each prediction can use.

Write a sequence as `[a, b, c, d]`. At each position the model sees the prefix ending there. Its targets are `[b, c, d, a]`. The first three predictions ask for an independent future bit. The final target asks for a bit already seen at the very beginning. A model has to carry or retrieve that information across positions.

This is a small experiment in the style of a GPT decoder. It isolates causal attention, residual paths, position information and token prediction from the complexities of a natural-language dataset. Enumerating every input lets us prove when an unexpectedly low loss is evidence of a bug.

## Derive the best possible per-position loss

All sixteen inputs occur once with equal weight. For any fixed prefix shorter than four bits, the remaining possibilities are balanced between zero and one at the next position. Assigning probability `p` to one gives expected loss `−0.5 log p − 0.5 log(1 − p)`. The minimum occurs at `p = 0.5`, yielding `log(2)` nats.

| Position | Visible bits | Target | Best possible loss |
| --- | --- | --- | --- |
| 0 | a | b | log 2 |
| 1 | a, b | c | log 2 |
| 2 | a, b, c | d | log 2 |
| 3 | a, b, c, d | a | Approaches zero |

A decoder can approach zero loss on the last bit by making the correct logit much larger than the other. The mean across all positions approaches `3 log(2) / 4 ≈ 0.51986`. A deterministic classifier can be correct on half of each of the first three targets and all of the last ones. Its best joint token accuracy over these equally weighted positions is 62.5 percent.

### Quick check

Use eight independent bits, shift the next-bit targets in the same way and copy the first bit at the end. How many positions remain inherently unpredictable?

> Count positions whose target is still outside their visible prefix.

**7**. Only the final target comes from known history. The mean loss floor becomes seven eighths of log two.

## Read the decoder one residual at a time

The program lists all binary tuples with `itertools.product`. It creates targets by shifting the last three columns left and appending the first. The input combines trainable token and position tables. Position information makes the first token distinguishable from a later token with the same bit.

The first normalization feeds two attention heads. The upper triangular Boolean mask passed to `MultiheadAttention` marks future keys as forbidden. The module returns a tuple, so element zero supplies the attention output for the residual addition. A second normalization and feed-forward transformation update each position before the final classifier.

Cross-entropy receives the class dimension in slot one after transposition. Setting `reduction="none"` preserves the loss for every example and position. The recorded final vector is about `[0.693, 0.693, 0.693, 0]`. Reporting only the scalar mean would obscure the one position where learning is visible.

## Certify the information limit by counting prefixes

Compute the best achievable log loss for every position directly from the empirical target distribution within each visible prefix. This experiment needs no trained model or optimization.

```python
from collections import Counter, defaultdict
from itertools import product
from math import isclose, log

rows = list(product((0, 1), repeat=4))
floors = []
for t in range(4):
    groups = defaultdict(Counter)
    for row in rows:
        groups[row[:t+1]][row[(t+1) % 4]] += 1
    cost = sum(-n * log(n / sum(group.values()))
               for group in groups.values() for n in group.values())
    floors.append(cost / len(rows))
print(floors)
assert all(isclose(v, log(2)) for v in floors[:3])
assert floors[3] == 0
```

Each prefix group contributes its count times its empirical entropy. Extending the visible slice by one extra token would reveal the answer for the first three positions. Try that change and predict which assertion breaks. This test gives a way to detect an impossible training result before inspecting every network weight.

## Decide whether copying proves algorithmic generalization

The decoder gets all sixteen final bits correct. A teammate claims it has learned to copy at arbitrary lengths. Identify two limitations and propose a more demanding experiment.

> Inspect which lengths the position embedding accepts and which sequences were held out.

### Worked solution

The training set exhausts the four-bit domain and the position table supports only four slots. Perfect performance establishes the learned behavior on that finite task. Build a model that accepts longer contexts, train on a defined range of lengths and reserve unseen lengths and prefixes for evaluation. Randomize the intervening bits and compare with a model that sees only the latest token. Report final-bit accuracy by length along with suffix-invariance tests to detect information leaks.
