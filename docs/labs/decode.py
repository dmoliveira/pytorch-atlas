"""Sample with temperature and top-k

A trained model returns logits, yet a story needs a single next symbol. Divide the logits by a positive temperature, keep the k highest and sample from their normalized probabilities. This procedure works for recurrent and transformer decoders alike. Here a frozen four-symbol transition table makes every decision inspectable.

Lower temperatures sharpen the odds and higher temperatures flatten them. Truncation removes all mass outside the candidates. Compare the entropy of the first decision with actual generated strings. A fixed random seed helps compare runs, though one sample cannot describe the whole distribution.

If k is one and every row has a unique maximum, can raising the temperature introduce a different character?

No. A positive finite temperature preserves logit order in exact arithmetic. With one candidate, all probability goes to that same symbol.

Remove truncation and make the temperature 1000. What value does first-step entropy approach in bits?

With four allowed symbols, near-equal scaled logits make probabilities approach one quarter each. The entropy approaches two bits. Keep only two candidates and the ceiling falls to one bit.

Why can a high-temperature sample still omit most of the vocabulary?|Top-k has already excluded the other tokens|Temperature makes every token equally likely at any value|The random seed changes the vocabulary

Positive scaling preserves logit order. No excluded symbol is available to the sampler.

Andrej Karpathy · The Unreasonable Effectiveness of Recurrent Neural Networks (2015)|https://karpathy.github.io/2015/05/21/rnn-effectiveness/
"""

import torch

alphabet = "abcd"
table = torch.tensor(
    [
        [0.0, 3.0, 2.0, 1.0],
        [1.0, 0.0, 2.0, 4.0],
        [2.0, 1.0, 0.0, 3.0],
        [4.0, 2.0, 1.0, 0.0],
    ]
)


def generate(temp, k):
    scores, ids = (table / temp).topk(k, dim=1)
    probs = scores.softmax(1)
    entropy = -(probs[0] * probs[0].log2()).sum()
    rng = torch.Generator().manual_seed(8)
    token, text = 0, "a"
    for _ in range(24):
        j = torch.multinomial(probs[token], 1, generator=rng).item()
        token = ids[token, j].item()
        text += alphabet[token]
    return entropy.item(), text


for k, temperature in [(1, 1.0), (4, 0.3), (4, 2.0), (2, 2.0)]:
    bits, text = generate(temperature, k)
    print(f"k {k}  T {temperature}  {bits:.2f} bits  {text}")
assert generate(0.5, 1) == generate(3, 1)
