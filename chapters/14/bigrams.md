# How can a model invent a name it has never seen?

Suppose you know how often each letter follows every other letter in a small collection of names. You could start with a likely first letter, roll a weighted die to choose the next one and keep going until a stop symbol appears. Each local choice comes from the collection, yet the complete path can be new. This is the idea behind a character bigram generator.

A bigram is an ordered pair of neighboring symbols. A first-order model assumes the next symbol depends on the current one. Earlier characters influence the path taken to reach the current state but no longer affect the next probability row. This assumption makes the whole model inspectable, including the places where it forgets useful information.

Following the character-model approach illustrated in Karpathy’s makemore, reserve a dot for boundaries. Starting a name means entering the dot state. Sampling a dot after a character ends the name. For a string of length `L` the training sequence contributes `L + 1` transitions, including both boundary events. The stop rule is thus learned from counts along with the spelling patterns.

## Reconstruct a generator from three names

Train on `ana`, `an` and `na`. Write them as `.ana.`, `.an.` and `.na.`. Tally the transitions leaving each symbol. Each row must use its own total because characters can occur different numbers of times.

| Current | Next dot | Next a | Next n | Total |
| --- | --- | --- | --- | --- |
| dot | 0 | 2 | 1 | 3 |
| a | 2 | 0 | 2 | 4 |
| n | 1 | 2 | 0 | 3 |

The probability of generating exactly `an` is the product of starting with a, following it with n and stopping there. That gives `(2/3) × (2/4) × (1/3) = 1/9`. Omitting the last factor would measure the chance of starting with `an`, including longer completions.

A single letter `a` never appears as a complete training name. The model can still generate it with probability `(2/3) × (2/4) = 1/3`. The row for a has forgotten whether the current a came from the start or from n. It borrows an ending from the longer names.

### Quick check

What is the probability of generating the exact one-letter string `n`? Give a decimal rounded to three places.

> Combine the probability of leaving the dot for n with the probability of stopping immediately after n.

**0.111**. One third of starts give n and one third of transitions from n end the name. Their product is one ninth.

## Locate the count model in the Python generator

The lab makes a fixed symbol order by sorting the letters and placing the dot first. For each name, zipping the prefixed string with the suffixed string forms consecutive transitions. For `mira` these include dot to m, m to i, i to r, r to a and a to dot.

Inspect the row for r. It appears before a in `mira` and `mora`, before o in `miro` and before i in `nori`. This produces probabilities 0.5, 0.25 and 0.25. The row-sum check verifies normalization. The generator starts at index zero, draws one successor from the current row and updates its state. The twenty-step cap protects the display from long loops. An ellipsis indicates truncation.

## Erase the initial history and verify the consequence

Construct the three-name model in plain Python. Score two unseen strings and compare their probabilities. Trace exactly where the stop factor enters each calculation.

```python
from collections import Counter
from fractions import Fraction
from math import prod

pairs = Counter((a, b) for w in ["ana", "an", "na"]
                for a, b in zip("." + w, w + "."))
totals = Counter()
for (a, b), count in pairs.items():
    totals[a] += count

def probability(word):
    return prod(Fraction(pairs[a, b], totals[a])
                for a, b in zip("." + word, word + "."))

print(probability("a"), probability("n"), probability("an"))
assert probability("a") == Fraction(1, 3)
assert probability("n") == probability("an") == Fraction(1, 9)
```

The shorter unseen string `a` receives more probability than the observed `an`. A locally consistent probability table can give a surprising global ranking. For long strings, adding log probabilities is numerically more practical than multiplying many small floating-point values.

## Prove a limit on memory

Two training collections contain `ab, cb` and `aba, cba` respectively. Suppose both collections are combined and every string appears once. After reading `ab`, can the bigram model tell whether the next event is termination or another a? Would keeping two characters resolve this particular ambiguity?

> Count continuations of the exact prefix `ab`. Compare them with continuations after `cb`.

### Worked solution

The combined row for b contains two endings and two transitions to a. After `ab` the model gives each outcome probability one half. A two-character model also sees one ending and one a after the exact context `ab`. Longer history can resolve collisions between different prefixes. It cannot turn conflicting continuations of an identical prefix into a deterministic rule. A useful generator should preserve that uncertainty.
