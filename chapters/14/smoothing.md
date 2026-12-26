# Should one unfamiliar transition erase an entire sequence?

A character model has seen hundreds of transitions. It predicts most of a held-out name well, yet assigns zero probability to one pair. Multiplying the transition probabilities makes the complete sequence probability zero. Its negative log likelihood becomes infinite. This behavior follows directly from trusting the empirical table to describe every possible future event.

Additive smoothing reserves some probability mass for unobserved successors. In a row with counts `cⱼ`, total `N` and `K` possible next symbols, assign `pⱼ = (cⱼ + α) / (N + Kα)`. The denominator changes along with the numerator. For positive `α` every symbol in the vocabulary has a positive probability. An entirely unobserved context receives a uniform row.

The smoothing strength determines how much evidence the data must provide to overwhelm a uniform starting point. A row with a thousand observations changes little when each entry gains half a count. A row with only one observation can change dramatically. Choose the strength on validation data that represents the types of novelty you expect to encounter.

## Price a surprise in natural logarithms

Assume one context has three possible successors with counts 3, 1 and 0. A validation set asks for the first successor once and the unseen third successor once. Compare the row under three strengths.

| Added count | First probability | Second probability | Third probability |
| --- | --- | --- | --- |
| 0 | 3/4 | 1/4 | 0 |
| 1 | 4/7 | 2/7 | 1/7 |
| 4 | 7/16 | 5/16 | 4/16 |

With one added count, the two evaluated probabilities multiply to `4/49`. Average negative log likelihood is `−log(4/49) / 2`, about 1.253 nats per transition. Exponentiating that average gives perplexity 3.5. Perplexity can exceed the number of possible symbols when the model assigns unusually small probability to observed events.

As the added count grows without bound, the three probabilities approach one third. The uniform model has perplexity three on this vocabulary. It would outperform the poorly matched row on these two observations, while sacrificing useful information about its common successor.

### Quick check

For the same counts, add two to every entry. What probability does the previously unseen third successor receive?

> The original total is four. Include all three added counts in the new denominator.

**0.2**. Its adjusted count is two and the row total is ten. Adding two only to the numerator would leave a row that fails to sum to one.

## Follow the unseen transition through the program

The lab reserves eight possible symbols including the boundary marker. It turns a pair of integer IDs into one flat index using `x * k + y`. Counting those indices and reshaping creates a square matrix, with `minlength` preserving unobserved entries even at the end of the vocabulary.

The held-out name `riva` starts with dot followed by r. No training name starts there. The existence of transitions from r to other characters cannot help this first step. The unsmoothed table therefore produces an infinite negative log likelihood. At `α = 0.05` the recorded perplexity is around 2.95. At 100 it is close to eight. The code averages over transitions, giving longer names more weight than shorter ones.

## Compare two ways to reserve probability mass

One engineer adds the same pseudo-count to two rows. A colleague mixes each empirical distribution with ten percent uniform probability. Predict which method will have a stronger effect on the rare context.

```python
import torch

counts = torch.tensor([[1., 0.], [100., 0.]])
smoothed = (counts + 1) / (counts + 1).sum(1, keepdim=True)
empirical = counts / counts.sum(1, keepdim=True)
mixed = .9 * empirical + .1 / counts.shape[1]
print(smoothed[:, 1].tolist(), mixed[:, 1].tolist())
torch.testing.assert_close(smoothed[:, 1], torch.tensor([1/3, 1/102]))
torch.testing.assert_close(mixed[:, 1], torch.tensor([.05, .05]))
```

Adding one gives the unseen successor a third of the rare row and under one percent of the frequent row. Fixed interpolation gives it five percent in both. The methods answer different questions about how confidence should grow with evidence. The empirical division in this interpolation example assumes both rows have observations. An empty row needs a separate fallback.

## Fix an evaluation involving new characters

A training alphabet contains only letters a through z and the boundary symbol. Validation contains a character outside that set. A student raises alpha from 0.1 to 100, yet the tokenizer still fails. Explain why and propose two valid evaluation policies.

> Determine whether the new symbol has a column in the matrix before applying the probability formula.

### Worked solution

Smoothing changes probabilities for existing columns. The new character has no ID and cannot index the table. One option is to reserve an unknown symbol before fitting and map out-of-vocabulary characters to it consistently. Another is to define a byte vocabulary and retrain the model on bytes. Record how many unknowns appear and which units the score averages over. Character and byte perplexities cannot be compared directly without converting to a common evaluation unit.
