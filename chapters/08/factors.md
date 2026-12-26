# What can six ratings tell us about twelve pairs?

A campus library recommends technical workshops. Each student has rated only a few sessions. Filling every blank with zero would turn a lack of exposure into a strong negative opinion. Begin with the observed triples, one student ID, one workshop ID and one rating. Let the model propose scores for the rest while keeping their uncertainty in mind.

Matrix factorization gives each student a vector and each workshop a vector of the same length. The predicted preference is their dot product. If these vectors have `d` coordinates, `U` students and `I` workshops require `(U + I)d` parameters. An unconstrained score table needs `UI` entries. The smaller representation can share patterns across rows and columns when the catalog is large and `d` is modest.

The coordinates are latent, meaning we learn them indirectly from ratings. They need no fixed names such as “mathematics” or “design.” Rotating all vectors by the same orthogonal transformation preserves every dot product. Different training runs can therefore produce different axes while giving equivalent recommendations.

## Compute a small preference table

Use two students with vectors `[2, 1]` and `[0, 3]`. Represent the workshops by A = `[1, 1]`, B = `[2, 0]` and C = `[−1, 1]`. Evaluate each score by multiplying matching coordinates and adding.

| Student | A | B | C | Highest score |
| --- | --- | --- | --- | --- |
| 0 | 3 | 4 | −1 | B |
| 1 | 3 | 0 | 3 | A and C |

Suppose student 0 actually gave A a rating of 5. The residual is `3 − 5 = −2`. For half the squared error, the gradient with respect to the student vector is the residual multiplied by A’s vector, giving `[−2, −2]`. A positive learning rate therefore moves this student closer in score to A. Other workshops can also move up or down in that student’s ranking even if their own vectors are held fixed.

### Quick check

Hold all workshops fixed and take one gradient step of size 0.1 on student 0 using the gradient above. What is the new score for A?

> Subtract one tenth of the gradient from the original student vector. A sums the two coordinates.

**3.4**. The student becomes `[2.2, 1.2]`. This update also raises B’s score from 4 to 4.4.

## Distinguish training pairs from the full matrix

The lab uses `Embedding` as a trainable row lookup. The two index arrays have six entries each. Multiplication followed by `sum(1)` forms six paired scores. Taking a matrix product at this stage would create all cross-pairs, changing which labels meet which predictions.

The mean squared error covers only the six observed pairs. A second term penalizes the average squared magnitude of both complete embedding tables. It can affect even an unused row, but supplies no evidence about that row’s preferences. At the end, `users.weight @ items.weight.T` creates all twelve estimates. The recorded matrix includes negative scores and one near six. An unconstrained dot product can leave the original rating range.

For this tiny dataset the embeddings actually contain 14 trainable scalars, more than the 12 scores. The example teaches parameter sharing and partial observation. Compression becomes persuasive at a larger scale.

## Give an unknown item an accidental label

Train one student vector against just the first of two fixed items. Compare its gradient with the result of adding an invented zero rating for the unseen second item. Use a sum in both versions to isolate the extra term.

```python
import torch

person = torch.tensor([1., 2.], requires_grad=True)
items = torch.eye(2)
scores = items @ person
observed = (scores[0] - 3).square()
g_real, = torch.autograd.grad(observed, person, retain_graph=True)
g_filled, = torch.autograd.grad(observed + scores[1].square(), person)
print(g_real.tolist(), g_filled.tolist())
torch.testing.assert_close(g_real, torch.tensor([-4., 0.]))
torch.testing.assert_close(g_filled, torch.tensor([-4., 4.]))
```

The extra target introduces a gradient of four along a coordinate with no observed feedback. An implicit-feedback system may deliberately sample unobserved pairs as negatives. That decision defines a new objective whose sampling assumptions need evaluation. An accidental zero fill can implement it without anyone noticing.

## Design a cold-start evaluation

A new semester includes returning students, first-time students and workshops with no ratings. Propose a split and a prediction fallback that let you evaluate performance on both established and unseen entities.

> Use the date of the recommendation as a boundary. Count which table rows received any training evidence before that date.

### Worked solution

Fit on earlier interactions and freeze the catalog as it would appear at the evaluation date. Partition later queries by whether both IDs, only one or neither appeared during fitting. Report results by group and the number of queries each covers. For new students, fall back to eligible popular items computed from training history. For new workshops, use content features or a controlled exploration policy. Evaluate those policies explicitly. A random vector assigned to an unseen ID has no learned basis for personalization.
