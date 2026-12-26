# Can a model generate valid patterns it never sees at sampling time?

A toy machine emits one of two patterns, `1100` or `0011`, with equal frequency. Each bit individually looks like a fair coin. The dependence between bits carries all the structure. A model can match every individual bit frequency perfectly and still produce invalid strings most of the time.

A variational autoencoder gives the bits a shared hidden cause. The encoder maps each observed pattern to a distribution over a latent variable `z`. A decoder maps a draw of `z` to four probabilities. The bits can be independent conditional on that draw and still be strongly related after averaging over the shared latent variable.

During training the reconstruction term rewards explaining the input. A KL penalty encourages the encoder distributions to remain near a prior, here a unit normal. These two terms form the negative evidence lower bound when weighted equally with the appropriate likelihood. During generation we have no input to encode, so we sample directly from the prior. Evaluating this route separately catches models that reconstruct well but generate poorly.

## Compare two generators with identical bit frequencies

Imagine a decoder that flips between two modes with equal probability. Within each mode it copies the corresponding pattern, independently flipping each bit with probability 0.1. Compare it with four independent fair bits. Either mode can make a valid pattern by getting all bits right or by flipping all four.

| Generator | Exact mode copied | Opposite pattern | Total valid probability |
| --- | --- | --- | --- |
| Independent fair bits | 1 / 16 | 1 / 16 | 0.125 |
| Mode with 10% bit errors | 0.9⁴ | 0.1⁴ | 0.6562 |
| Perfect balanced modes | 1 | 0 | 1 |

In each row the probability of a one at any fixed position is one half. The second row already gives more than five times the valid mass of the first. The latent choice supplies the dependence missing from independent flips.

### Quick check

A generator produces 500 samples. It emits `1100` 330 times and `0011` 120 times. What percentage of all samples is valid?

> Add the counts of both accepted patterns before dividing by the sample count.

**90**. The 450 valid strings make up 90 percent of the draws. Their split also reveals that one mode is much more common than the other.

## Locate the two sources of randomness

The encoder emits two numbers per example. The call to `chunk(2, 1)` splits them into a mean and a log variance. A standard normal draw supplies the training noise. The decoder returns four logits, and binary cross-entropy with logits evaluates the sampled reconstruction in a numerically stable way.

Summing the reconstruction errors and dividing by `len(x)` gives four bit contributions per example. The KL uses a mean because this example has just one latent coordinate per row. With multiple coordinates you would usually sum their contributions within each row before averaging the batch.

At generation time `torch.randn(1000, 1)` samples the prior and `torch.bernoulli` samples individual bits. The comparison broadcasts a thousand strings against two patterns. The recorded counts of 437 and 416 give 853 valid strings. Reconstruction loss also rises between steps 200 and 400. It is a noisy per-batch estimate, so compare multiple draws and training runs before selecting a checkpoint.

## Enumerate every string instead of drawing samples

For the two-mode decoder from the table, compute its complete probability distribution. Sum over both possible latent modes and check the marginal probability of every bit exactly up to numerical precision.

```python
from itertools import product
import torch

strings = torch.tensor(list(product([0., 1.], repeat=4)))
modes = torch.tensor([[1., 1., 0., 0.], [0., 0., 1., 1.]])
match = strings[:, None, :] == modes[None, :, :]
conditional = torch.where(match, 0.9, 0.1).prod(-1)
mass = conditional.mean(1)
valid = match.all(-1).any(1)
print(mass @ strings, mass[valid].sum())
torch.testing.assert_close(mass.sum(), torch.tensor(1.))
torch.testing.assert_close(mass @ strings, torch.full((4,), 0.5))
torch.testing.assert_close(mass[valid].sum(), torch.tensor(0.6562))
```

The product combines independent bit decisions conditional on a particular mode. Taking the mean over the two modes comes afterward. Reversing these operations destroys the shared cause. Try computing the product of the averaged bit probabilities and inspect the resulting valid mass.

## Choose metrics when a model drops a mode

Model A emits only `1100`. Model B emits 460 copies of each correct pattern and 80 invalid strings in a thousand attempts. Compare them with validity and the total variation distance to the balanced target. Which would you keep for a simulator?

> Total variation is half the sum of absolute differences between the two probability distributions. The target puts zero mass on every invalid string.

### Worked solution

A has perfect validity and distance `(0.5 + 0.5) / 2 = 0.5`. B has 92 percent validity and distance `(0.04 + 0.04 + 0.08) / 2 = 0.08`. B better represents the desired distribution. If valid strings are easy to recognize, rejecting its invalid outputs yields a balanced accepted sample in the reported counts. Record the rejection cost and check the balance on fresh draws.
