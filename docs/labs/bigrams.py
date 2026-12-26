"""A name generator you can audit

A catalog of tiny robots needs names. Count which character follows each character in six invented names. A single dot marks both the beginning and end of a name. The dot row learns initial letters and a transition back to the dot ends a sample.

A row of counts becomes a categorical distribution after division by its own sum. Sampling from one row at a time discards everything except the current letter. This Markov assumption is why the model can splice together familiar pieces in combinations it has never observed. Keep a generation limit in case a path cycles.

From the names below, list all the ways to leave the letter r and predict their probabilities.

The outgoing letters are a in mira and mora, o in miro and i in nori. The probabilities for a, o and i are 1/2, 1/4 and 1/4.

Append the name roro once. Recompute the probability of o after r. How many transitions did the new name add in total?

Initially r leads to a twice, i once and o once. The new name adds two r to o transitions, so o gets three out of six. A four-letter name with boundaries adds five transitions.

What does the dot row estimate?|The distribution of first characters|The number of distinct names|The probability of each full name

Every training name contributes exactly one transition from the start marker to its first letter.

Andrej Karpathy · makemore|https://github.com/karpathy/makemore
"""

import torch

names = "mira miro mora nori nova niva".split()
alphabet = "." + "".join(sorted(set("".join(names))))
counts = torch.zeros(len(alphabet), len(alphabet))
for name in names:
    for a, b in zip("." + name, name + "."):
        counts[alphabet.index(a), alphabet.index(b)] += 1
p = counts / counts.sum(1, keepdim=True)
torch.testing.assert_close(p.sum(1), torch.ones(len(alphabet)))
print(
    "after r",
    {b: round(float(v), 3) for b, v in zip(alphabet, p[alphabet.index("r")]) if v},
)
rng = torch.Generator().manual_seed(17)
for _ in range(6):
    i, sample = 0, ""
    for _ in range(20):
        i = torch.multinomial(p[i], 1, generator=rng).item()
        if i == 0:
            break
        sample += alphabet[i]
    print(sample if i == 0 else sample + "…")
