# Recommend a reading list

A library can show ten suggestions to each reader. A learned recommender seems more personal than a list of popular books. Does it actually help people find the next book they will read?

## Construct a small catalog

The generator creates 72 books in six topics. Within each topic the first book is twelve times as likely to be drawn as the last before other weights are applied. Each reader has one preferred topic with ten times the normal weight. Draw six distinct books per reader, preserving the order of the draw as a simulated history.

For 72 known readers, use the first four events for training and the fifth as a validation target. Reserve the sixth. The remaining 18 readers are new. Their first event is the validation target, and no earlier history is available. Both cohorts face the same catalog. The known readers must receive suggestions outside their four observed books.

The validation task has one relevant item per reader. A hit at rank three contributes one to recall at five and one third to reciprocal rank. A hit at rank seven contributes zero to recall at five and one seventh to reciprocal rank. Those metrics answer different questions about the usefulness of a short list.

## Compare popularity, learned factors and topic vectors

Popularity counts how many known readers saw each book. The factor model learns eight numbers per reader and per book. It uses the dot product as a score, then normalizes over the full catalog to fit the four observed events. The content model averages topic indicators across a reader’s history and ranks books by their topic scores.

Remove consumed books before sorting. Break tied scores by ascending book ID. Both personalized models use popularity for a reader without history. The table counts hits at ranks one, five and ten for known readers and at rank ten for new readers. Read the group size before converting a count to a rate.

```python
import torch
from torch import nn
from torch.nn import functional as F


def reading_log():
    # Simulate 90 readers and six topics with 12 books each.
    rng = torch.Generator().manual_seed(81)
    topic = torch.arange(72) // 12
    events = []
    for user in range(90):
        interest = torch.where(topic == user % 6, 10.0, 1.0)
        traffic = 1.0 / (1 + torch.arange(72) % 12)
        events.append(torch.multinomial(interest * traffic, 6, generator=rng))
    return topic, torch.stack(events)


def study():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    topic, log = reading_log()
    history = log[:72, :4]
    target = torch.cat([log[:72, 4], log[72:, 0]])
    assert (log.sort(1).values.diff(dim=1) > 0).all()
    seen = F.one_hot(history, len(topic)).sum(1).bool()
    popularity = seen.sum(0).float().expand(len(log), -1)

    # Each observed interaction receives equal weight. All books compete.
    user, book = nn.Embedding(len(history), 8), nn.Embedding(len(topic), 8)
    opt = torch.optim.Adam([*user.parameters(), *book.parameters()], lr=0.04)
    for _ in range(100):
        logits = user.weight @ book.weight.T
        objective = -logits.log_softmax(1).gather(1, history).mean()
        penalty = user.weight.square().mean() + book.weight.square().mean()
        opt.zero_grad()
        (objective + 0.03 * penalty).backward()
        opt.step()

    with torch.inference_mode():
        factors = user.weight @ book.weight.T
        tags = F.one_hot(topic, 6).float()
        content = tags[history].mean(1) @ tags.T
        # For readers without a history, both personalized methods fall back.
        scores = [
            popularity,
            torch.cat([factors, popularity[72:]]),
            torch.cat([content, popularity[72:]]),
        ]
        excluded = torch.zeros_like(popularity, dtype=torch.bool)
        excluded[:72] = seen
        hits = []
        for score in scores:
            ranking = score.masked_fill(excluded, -torch.inf).argsort(
                dim=1, descending=True, stable=True
            )
            assert not excluded.gather(1, ranking[:, :10]).any()
            hits.append(ranking[:, :10] == target[:, None])
        found = torch.stack(hits, dim=0)
    rows = [
        [f"Known · {k}", *found[:, :72, :k].sum((1, 2)).tolist()] for k in (1, 5, 10)
    ]
    rows.append(["New · 10", *found[:, 72:].sum((1, 2)).tolist()])
    assert rows[-1][1] == rows[-1][2] == rows[-1][3]
    answer = (rows[2][2] - rows[2][1]) * 100 / 72
    return rows, answer
```

Readers with a hit · 72 known readers or 18 new readers

| Group · List size | Popularity | Factors | Topics |

## Discover where the ranking changes

The topic model finds the next book for 18 known readers at rank one. Popularity gets two. At rank ten, popularity finds 36 targets and the topic model finds 35. The ordering at the top matters when the interface displays only one suggestion. A longer list can change the preferred method.

The learned factors reach 22 targets at rank ten. They have only four positive examples per reader and no topic labels. The objective rewards fitting those examples, yet the application removes every one of them from the list. Try stronger regularization or a shorter training run and see whether the held-out results improve.

Every method finds 11 new readers’ first books because they all use the same fallback. A claim that a personalized model solves the cold-start problem would need evidence from a different policy. Try asking for a preferred topic at signup, then evaluate how an incorrect answer changes the result.

## Quantify the cost of a model choice

For known readers at a list size of ten, calculate the recall of the factor model minus the recall of popularity. Express the signed difference in percentage points to two decimal places.

> Subtract the two hit counts and divide by the number of known readers. Multiply by 100.

**-19.44** percentage points. The models find 22 and 36 targets respectively. The difference is `100 × (22 − 36) / 72`. Using 90 as the denominator would mix in readers who never received a personalized score.

## Trace one recommendation

Choose a reader and list their four observed books, topic counts and the target. Sort the remaining books by popularity and trace the first ten positions by hand. Circle any ties and document the tie rule.

Construct a second ranking that omits the seen-item filter. Show how many useful slots disappear when previously consumed books remain eligible.

## Define the evaluation cohorts

Create a chronological log with stable reader and book IDs. Verify that each target appears strictly after its training events and that no validation interaction contributes to a popularity count.

Separate known readers, new readers and books with no training exposure. Choose a fallback for an empty history. State the denominator for each group and how you handle a reader with no eligible target.

## Calibrate the baseline

Measure recall at one, five and ten, mean reciprocal rank and the number of distinct books recommended. For each reader, confirm that a longer list cannot lower recall when the rankings are nested.

Try breaking ties randomly with a recorded seed. Compare the results with the fixed ID order and explain why repeated equal scores matter especially for topic vectors.

## Train with fewer assumptions

Change one of embedding width, training steps or regularization strength. Track training loss and validation recall together. Find a setting where the training objective improves but the held-out ranking gets worse.

Pair the trials by seed and reuse exactly the same candidate lists. Include at least one example that illustrates the difference between fitting known preferences and predicting a new item.

## Replace the exact scorer

Use a flat FAISS inner-product index on the learned item vectors. Compare its full ranking with matrix multiplication before removing seen items. Handle tied scores explicitly and inspect the first disagreement.

Try retrieving only ten candidates before filtering. Count how often the resulting list is too short, then try a larger search budget. Report the latency and recall change with the same queries.

## Deliver the reading list

Freeze the ranking, tie and fallback rules. Evaluate the sixth event for the known cohort and introduce a fresh reader cohort for a cold-start test. Report the two populations separately.

Share five anonymized or synthetic examples, your catalog coverage, the reproduction command and a recommendation for the default list size. Ask a partner to replay one ranking and verify that no training book appears.
