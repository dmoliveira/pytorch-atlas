# Can a neural layer reproduce a count table exactly?

A bigram model stores one distribution for every preceding symbol. A neural model learns scores and applies softmax. On this small problem the two descriptions can represent the same probabilities, which gives us a rare chance to calculate an optimum before running an optimizer.

Let the vocabulary contain `K` symbols and store a square matrix `W`. Represent context `i` by a one-hot vector, with a single one in position i and zeros elsewhere. Multiplying it by the matrix picks out row i. Indexing directly into `W` produces the same result without materializing a vector of zeros. The selected row contains logits for the next symbol.

For strictly positive counts, set each logit to the logarithm of its count. Exponentiation inside softmax recovers the counts. Division by the row sum recovers the empirical distribution. Adding any common constant to one row multiplies every unnormalized weight in that row by the same positive factor, which then cancels.

## Locate a stationary point without training

One context is followed by three possible symbols with effective counts 2, 3 and 5. For this row use the total negative log likelihood `L = −Σ cⱼ log pⱼ`. Differentiating through log-softmax gives `∂L/∂wⱼ = Npⱼ − cⱼ` where `N` is ten.

| Successor | Count | Probability at log count | Gradient contribution |
| --- | --- | --- | --- |
| A | 2 | 0.2 | 10 × 0.2 − 2 = 0 |
| B | 3 | 0.3 | 10 × 0.3 − 3 = 0 |
| C | 5 | 0.5 | 10 × 0.5 − 5 = 0 |

To derive the gradient, expand the loss as `N log(Σ exp(wⱼ)) − Σ cⱼ wⱼ`. The derivative of the log-sum-exp term contributes the predicted count and the linear term subtracts the observed count. Matching the two makes every derivative zero. The optimum has a whole family of equivalent logits because of the common shift.

### Quick check

Suppose the current probability of C is 0.4 while the effective count of C stays five out of ten. What is the derivative of the row’s total negative log likelihood with respect to its logit?

> Subtract the observed count from the expected count under the current distribution.

**-1**. The model expects four instances and the table contains five. Subtracting this negative derivative raises the C logit.

## Explain the tiny gradient in the lab

Some raw counts are zero. Taking their logarithms would produce negative infinity, so the program adds a half count to every cell first. The first adjusted row is `[0.5, 2.5, 1.5]` with total 4.5. Softmax of its logarithms gives about `[0.111, 0.556, 0.333]`.

The code verifies one-hot multiplication against row lookup, normalized log counts against direct frequency estimates and a shifted softmax against the original. Then it weights log probabilities by the same adjusted counts used to initialize the logits. Dividing by the grand count scales every derivative equally. The largest recorded gradient is around `1.5 × 10⁻⁸`. This is consistent with a stationary point in float32 arithmetic.

## Shift only one row and watch the gradient

Choose logits away from their optimum. Compare the total likelihood and gradient before and after a common shift. Then inspect the sum of the gradient coordinates.

```python
import torch

counts = torch.tensor([2., 3., 5.], dtype=torch.float64)
w = torch.tensor([.4, -.2, .1], dtype=counts.dtype, requires_grad=True)

def objective(z):
    return -(counts * z.log_softmax(0)).sum()

first = objective(w)
shifted = objective(w + 20)
g, = torch.autograd.grad(first, w)
g_shifted, = torch.autograd.grad(shifted, w)
print(g.tolist(), g.sum().item())
torch.testing.assert_close(first, shifted)
torch.testing.assert_close(g, g_shifted)
assert abs(g.sum().item()) < 1e-12
```

The loss and derivatives agree. Summing the derivatives gives `NΣpⱼ − Σcⱼ = 0`. A step that moves every logit equally has zero directional derivative. This property is a useful check on a hand-written softmax backward pass without knowing the correct value of every entry.

## Distinguish smoothing from shrinking logits

A colleague suggests adding a penalty proportional to the sum of squared logits instead of adding pseudo-counts. Would the common-shift invariance survive? Could two rows with identical predicted probabilities now have different objectives?

> Compare the penalty for `[0, 0]` and `[5, 5]` while holding the data counts fixed.

### Worked solution

Both rows produce a uniform distribution and identical likelihood. Their squared norms are zero and fifty. A positive penalty therefore favors the first representation. For any fixed probability row, subtracting its mean logit minimizes the squared norm among equivalent common shifts. Pseudo-counts change the target frequencies while preserving the shift invariance of the likelihood. A logit penalty changes the geometry of the optimization problem and cannot generally be substituted with the same numerical strength.
