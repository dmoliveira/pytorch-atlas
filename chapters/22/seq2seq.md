# How can a decoder practice with answers it will never receive at inference?

Reversing a string is easy to specify and surprisingly informative as a learning problem. The first predicted character depends on the end of the input. The last depends on its beginning. An encoder must retain the sequence, and a decoder must produce it in a new order while remembering how far it has progressed.

An encoder-decoder model first reads the source into a hidden state. The decoder uses this state to begin producing the target. In teacher forcing, the decoder receives the true previous target at each step. In free generation, it receives its own previous prediction. The difference changes the contexts under which later tokens are evaluated.

The first decoder input is a designated start token. At every later step the decoder input is one position behind the desired output. Giving it the current target would reveal the answer directly. During training, assembling the shifted input sequence in advance lets a recurrent layer process the full teacher-forced example with one interface call.

## Trace a wrong first prediction

Reverse the source `[2, 1, 3]`. The target is `[3, 1, 2]` and zero marks the start. Imagine a deterministic decoder that predicts 2 at the first step. With the correct previous token it can recover the remaining answers, while feeding back the mistake sends it down a different path.

| Step | Target | Forced input | Forced prediction | Free input | Free prediction |
| --- | --- | --- | --- | --- | --- |
| 1 | 3 | 0 | 2 | 0 | 2 |
| 2 | 1 | 3 | 1 | 2 | 3 |
| 3 | 2 | 1 | 2 | 3 | 1 |

The forced run gets two of three tokens right. The free run gets none. Both fail exact sequence matching. Up to the first error, the two runs receive identical prefixes and must make identical deterministic choices. An earlier mistake can change later token accuracy without changing whether the sequence has already failed.

### Quick check

A deterministic free run gets the first two target tokens right and misses the third. How many tokens must the teacher-forced run get right on this same three-token example?

> Compare the inputs to the decoder at all three steps, including the step where the error occurs.

**2**. The prefix entering the third step is still correct. The two predictions must agree at that step as well, so both miss the final token.

## Find the contract between the two GRUs

The baseline enumerates all 27 length-three strings over three ordinary symbols. The index split keeps six strings out of training. An embedding table maps IDs, including start symbol zero, into eight coordinates. The final 24-coordinate encoder state becomes the initial decoder state. The shared embedding and both GRUs appear in the `ModuleList` so the optimizer sees their parameters.

During training the decoder receives the shifted reversed sequence. During generation `reverse` supplies only the start token and feeds back the selected ID after each step. The fixed input length determines when to stop. A variable-length system would need a different stopping policy, often an end symbol and a length cap.

The recorded six held-out strings yield three exact matches in both modes. Token hits differ, 14 versus 15. The assertion compares the exact-match indicator per row. For this deterministic greedy decoder, a first mismatch must happen in both modes at the same position. Stochastic sampling or different decoding rules would change the argument.

## Reproduce error propagation without a neural network

Use a lookup rule for the next output. It predicts 2 after start, 2 after 1, 3 after 2 and 1 after 3. Enumerate every possible three-symbol target and verify the exact-match argument directly.

```python
from itertools import product

rule = [2, 2, 3, 1]
free = []
for _ in range(3):
    free.append(rule[free[-1] if free else 0])
differences = 0
for target in product((1, 2, 3), repeat=3):
    forced = [rule[previous] for previous in (0, *target[:-1])]
    a = sum(p == t for p, t in zip(free, target))
    b = sum(p == t for p, t in zip(forced, target))
    assert (a == 3) == (b == 3)
    differences += int(a != b)
print(free, differences)
assert differences > 0
```

The free sequence is always `[2, 3, 1]`. Some teacher-forced paths gain token matches because the supplied prefix repairs a past error. Others lose matches that free decoding obtained by accident. Report per-step performance alongside exact match when diagnosing a generation system.

## Test whether the model learned reversal

A student proposes that solving every length-three training example proves the network learned a general reversal algorithm. Design an evaluation that distinguishes memorization from systematic generalization. Include a control that removes the need to remember order.

> Vary length and symbol composition independently. Use two sources with identical symbol counts but different order.

### Worked solution

Train on a declared set of lengths and evaluate both unseen permutations at familiar lengths and entirely unseen longer lengths. Include pairs such as `[1, 2, 3]` and `[3, 1, 2]`, which share counts and have different reversals. A bag-of-symbols control or a target that simply sorts the symbols can show whether the data reward ignoring order. Report exact matches by length, the first error position and separate repeated-symbol cases. Genuine reversal requires preserving positional information across all of those tests.
