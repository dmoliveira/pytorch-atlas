# When is a wrong prediction unavoidable?

Imagine seeing four examples that all end in the same letter but have two different next letters. A predictor that sees only the final letter receives identical inputs for all four examples. Even unlimited hidden width cannot let a deterministic function choose different outputs for identical inputs. The missing information must come from somewhere else.

A fixed-context neural language model reads several preceding symbols. Each ID selects an embedding vector, and concatenating those vectors in order places each relative position in its own block of features. A nonlinear hidden layer can then learn interactions between symbols at different offsets. This follows the central idea of learning distributed representations and a next-symbol predictor together.

Increasing context changes both the available information and the number of possible histories. A vocabulary of size `V` has up to `Vᶜ` histories of length `c`. A direct table needs a distribution for every such history. An embedding network shares the same token rows and hidden transformation across many histories, which gives a route to generalization when the table is sparse.

## Calculate an accuracy ceiling from collisions

Suppose the training strings begin with the prefixes `car`, `cat`, `bar` and `bar`. The task is to predict just the third character. Count target frequencies after one-letter and two-letter histories.

| Visible history | Next r | Next t | Best correct count |
| --- | --- | --- | --- |
| a | 3 | 1 | 3 out of 4 |
| ca | 1 | 1 | 1 out of 2 |
| ba | 2 | 0 | 2 out of 2 |

The one-letter model can choose r every time and reach 75 percent. The two-letter model distinguishes the prefixes but still reaches at most three correct. Its probability estimates can improve despite unchanged accuracy. After `ba` it can assign full mass to r in a count model. After `ca` it can split the probability equally.

With one-character history the best empirical mean log loss is about 0.562 nats. With two characters, only the two `ca` cases remain uncertain, so the average falls to `0.5 × log(2)`, about 0.347. Accuracy discards changes in confidence that preserve the most likely symbol.

### Quick check

Change the two `ca` continuations to t and t. Keep the two `ba` continuations as r and r. What is the best one-letter accuracy, expressed as a decimal?

> All four examples still have a as the last character of the visible prefix.

**0.5**. Either constant choice gets two correct. A two-letter model can now separate the groups perfectly.

## Follow the windows through the network

The lab prepends enough boundary IDs to fill each initial context and appends a final dot as a prediction target. Each four-letter name therefore generates five examples. The first target is the first letter. Row 2 within a name predicts its third letter. The slice `[2::5]` selects exactly those rows for these fixed-length names.

The training names split evenly between `mi` followed by r and `ni` followed by v. With only i visible the model must return the same logits for both. A two-character model can use m versus n. The embedding width is four, so flattening gives either four or eight input coordinates. The recorded evaluation improves from one to two correct third letters. It provides no measurement of how plausible the complete generated names are.

## Show how pooling can erase order again

Even with two tokens available, averaging their embeddings removes order. Construct two reversed contexts and compare a pooled representation with an ordered concatenation. Design a linear score that reads the first position differently from the second.

```python
import torch

embedding = torch.eye(2)
ids = torch.tensor([[0, 1], [1, 0]])
tokens = embedding[ids]
pooled = tokens.mean(1)
ordered = tokens.flatten(1)
score = ordered @ torch.tensor([1., 0., -1., 0.])
print(pooled.tolist(), score.tolist())
torch.testing.assert_close(pooled[0], pooled[1])
torch.testing.assert_close(score, torch.tensor([1., -1.]))
```

Both pooled rows are `[0.5, 0.5]`. The signed score changes because concatenation preserves the positions. Wider context helps only when the representation and prediction layers can exploit the distinctions it contains.

## Replace the hard-coded evaluation stride

A new dataset contains names of varying lengths. The existing `[2::5]` slice now mixes third letters with other positions. Describe an indexing scheme and an evaluation rule that preserve the intended question for names of length one, two, three or more.

> Store the target offset and sequence identity when each training window is created. Decide whether an end marker counts as a letter.

### Worked solution

Emit a record containing the name ID, target position, context IDs, target ID and an end-marker flag. Select offset two under zero-based indexing and require a real letter. Names shorter than three characters have no eligible target. Report how many names and windows were excluded. Split on complete names before generating contexts so overlapping windows from a single name stay together. Evaluate full-sequence loss separately if termination quality also matters.
