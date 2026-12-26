# When does sampling change a model’s answer?

A language model supplies one logit per possible next token. The decoder turns those logits into an actual choice, appends the token and repeats. A single changed decision can alter every later input. Comparing two completed strings alone makes it difficult to see whether the model changed or only the sampling procedure changed.

Separate the decisions. Temperature divides logits by a positive scalar before softmax. A smaller temperature magnifies existing differences. A larger one shrinks them. For any two tokens with scores `sᵢ` and `sⱼ`, the probability ratio becomes `exp((sᵢ − sⱼ) / T)`. The ordering of distinct logits stays fixed for every positive finite temperature in exact arithmetic.

Top-k sampling keeps only the k highest scores and normalizes their probabilities over that subset. A token outside the subset has zero chance at that step. Temperature changes how probability is distributed among survivors. These choices describe a generation policy and can be changed without training new weights.

## Convert a pair of score gaps into odds

Choose three scores `[log 4, log 2, 0]`. Exponentiating at unit temperature gives weights 4, 2 and 1. At half temperature the scores double, which squares those weights. At double temperature the weights become their square roots.

| Setting | Relative weights | Probability of first token |
| --- | --- | --- |
| T = 1, k = 3 | 4, 2, 1 | 4/7 |
| T = 0.5, k = 3 | 16, 4, 1 | 16/21 |
| T = 1, k = 2 | 4, 2, 0 | 2/3 |
| T = 2, k = 1 | 2, 0, 0 | 1 |

Lower temperature and a smaller k can both concentrate mass. Only the truncation in this example forbids an otherwise possible continuation outright. When one token remains, no finite positive temperature can introduce a second choice. A temperature of zero requires an explicit greedy branch to avoid division by zero.

### Quick check

At temperature 0.5, keep only the top two tokens from the worked example. What is the probability of choosing the first token?

> Use the squared weights from the second row and remove the final candidate before normalizing.

**0.8**. The surviving weights are 16 and 4, so the first token receives 16 out of 20.

## Follow one random draw back to its vocabulary ID

The lab uses four letters and a fixed table of next-token scores. The current letter selects a row. `topk` returns both the selected scores and the original vocabulary IDs. After softmax, `multinomial` returns an index within this shorter candidate list. The lookup `ids[token, j]` converts that index back to the correct letter.

For the starting letter a, the largest score belongs to b. With `k = 1` the path continues to d, then a, repeating the same cycle. At higher temperature with all four choices available, the recorded first-step entropy rises to about 1.80 bits. The expression uses base-two logarithms and summarizes only that first row. Later steps can have different uncertainty because they use other rows.

## Prove a decoding bug with a two-token shortlist

Use a vocabulary where the two favorites have IDs far from zero. Compare the selected local indices with their original IDs and compute the entropy limit for the retained candidates.

```python
import math
import torch

scores = torch.tensor([-4., -1., 0., 4., 2.])
values, ids = scores.topk(2)
p = (values / 1e6).softmax(0)
entropy = -(p * p.log2()).sum()
choices = torch.tensor([0, 1, 0])
tokens = ids[choices]
print(ids.tolist(), tokens.tolist(), entropy.item())
assert tokens.tolist() == [3, 4, 3]
assert math.isclose(entropy.item(), 1., abs_tol=1e-5)
```

Interpreting local positions as vocabulary IDs would emit 0 and 1, both explicitly excluded. With an extremely large temperature the two surviving probabilities approach one half and their entropy approaches one bit. The other three tokens remain unavailable. Testing this mapping directly is more reliable than hoping a sampled string looks plausible.

## Compare decoders without confusing chance with quality

A colleague shows one fluent paragraph generated at low temperature and one repetitive paragraph at high temperature. Design a comparison that can support a statement about repetition, diversity and task performance.

> Keep the prompt set and model fixed. Decide what should be measured across multiple samples and what should be scored under the original model.

### Worked solution

Preselect prompts, maximum lengths, stop conditions and a grid of temperature and k values. Generate several completions per prompt and setting with recorded random seeds. Compare the fraction of repeated phrases, distinct continuations and an independent task measure such as pass rate on a fixed set of unit tests for programming prompts. Summarize paired differences by prompt and inspect failure examples. Score teacher-forced likelihood under the same original model separately. Changing the sampler can change the distribution of generated text while leaving the original logits for a fixed prefix identical.
