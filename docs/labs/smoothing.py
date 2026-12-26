"""What does an unseen pair cost?

A name that contains a single unseen transition receives zero probability under raw counts. The negative log of zero is infinite. Add a small pseudo-count to every possible transition before normalizing. This assigns probability to surprises at the expense of familiar pairs.

Fix the vocabulary in advance. Compare models on the same held-out names by summing log probabilities including the ending marker, then dividing by the total number of transitions. Exponentiating the mean negative log likelihood gives perplexity. Choose smoothing on this validation set and reserve fresh names for final testing.

The sequence ro appears in training. Does that guarantee a finite score for the held-out name riva?

No. The start-to-r transition has zero count. Multiplying by this zero makes the whole unsmoothed sequence impossible.

Increase alpha to one million. Compare perplexity with the number of possible next characters, including the dot.

All rows approach the uniform distribution over eight symbols. The average negative log probability approaches log(8) and perplexity approaches eight. Excessive smoothing erases the information in the counts.

Which transition alone makes riva impossible without smoothing?|The start marker to r|i to v|v to a

Every training name starts with m or n. Even if the remaining letters are familiar, a zero first factor forces the product to zero.

Jurafsky & Martin · N-gram Language Models|https://web.stanford.edu/~jurafsky/slp3/3.pdf
"""

import torch

vocab = ".aimnorv"


def pairs(words):
    return torch.tensor(
        [
            (vocab.index(a), vocab.index(b))
            for w in words.split()
            for a, b in zip("." + w, w + ".")
        ]
    ).T


x, y = pairs("mira miro mora nori nova niva")
a, b = pairs("riva nora")
k = len(vocab)
counts = torch.bincount(x * k + y, minlength=k * k).view(k, k)
for alpha in (0.0, 0.05, 0.5, 2.0, 100.0):
    p = (counts + alpha) / (counts + alpha).sum(1, keepdim=True)
    nll = -p[a, b].log().mean()
    print(f"alpha {alpha:6g}   nats {nll:.3f}   perplexity {nll.exp():.3f}")
    assert bool(torch.isfinite(nll)) == (alpha > 0)
