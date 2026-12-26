# How good are the first three recommendations?

A student opens an app that displays three recommended projects. There are hundreds of eligible projects, but only three fit on the first screen. The evaluation should reflect what the student could actually choose. An accurate prediction deep in a list may have little effect on that experience.

Start with a decision time. Use interactions before it to train the recommender and identify previously seen projects. Construct an eligible catalog as it existed then. Later interactions supply one source of relevance labels. These labels are incomplete because students cannot choose projects they never encounter. State how the evaluation handles missing feedback and unavailable items.

Precision at `k` asks how many of the displayed positions are useful. Recall at `k` asks what fraction of all known relevant eligible projects appear. Reciprocal rank rewards an early first hit. These measures encode different goals. A student seeking one prerequisite may care about the earliest useful result. A curator assembling a reading list may care about coverage.

## Rebuild a list after filtering

The score order is A, B, C, D, E, F. The student has already completed A and C. Future records indicate B, E and F are relevant. Build a three-place list by skipping completed projects and filling the screen from the remaining candidates.

| Candidate | Original rank | Display rank | Relevant |
| --- | --- | --- | --- |
| B | 2 | 1 | Yes |
| D | 4 | 2 | No |
| E | 5 | 3 | Yes |
| F | 6 | 4 | Yes |

Two of the three displayed items are relevant, so precision is `2/3`. There are three known relevant items, giving recall `2/3` too. Their equality is a coincidence of denominators. The first hit is at position one, so reciprocal rank is one. If we truncated before removing completed items, only B would survive on screen.

### Quick check

Increase the display limit to four and keep the same eligible rankings. What is precision at four as a decimal?

> The newly visible item is F. Count the relevant positions in the enlarged list.

**0.75**. Three of the four results are relevant. Recall becomes one because the list now covers all known relevant items.

## Translate the list comprehension into a policy

The baseline builds a new list excluding the set `seen` and then takes its first three elements. The resulting IDs are 3, 5 and 4. Starting `enumerate` at one makes the displayed position agree with a human rank. The hit positions are 2 and 3, so the reciprocal rank is 0.5. The conditional gives zero when no displayed item is relevant.

The lab assumes distinct candidate IDs, enough eligible items to fill the screen and a nonempty relevance set. Real evaluation code must decide what to do if any assumption fails. Duplicate rows could count one project twice. A user with no future positives has undefined recall. Keep a count of excluded queries and explain the rule.

## Let two users disagree about the average

One student has one known relevant project. Another has nine. Both see three recommendations. Compute the mean of their individual recalls and the ratio of their combined hit count to their combined relevant count.

```python
import numpy as np

rankings = [[4, 1, 2], [7, 8, 40]]
relevant = [{4}, set(range(1, 10))]
hits = np.array([len(set(row) & truth)
                 for row, truth in zip(rankings, relevant)])
sizes = np.array([len(truth) for truth in relevant])
macro = (hits / sizes).mean()
pooled = hits.sum() / sizes.sum()
print(hits.tolist(), macro, pooled)
np.testing.assert_allclose([macro, pooled], [11 / 18, .3])
```

The first student has perfect recall and the second gets two ninths. Giving each student equal weight yields about 0.611. Pooling all known relevant items yields 0.3. The latter gives the more active student nine times as much influence. Report both if your stakeholders care about individual experience and total coverage.

## Locate the loss in a two-stage system

A retrieval stage produces 20 candidates for a student with ten relevant projects. Only four of the relevant projects enter the candidate set. The final ranker displays three relevant items in its first five places. Compute candidate recall, final precision and final recall. Could an ideal ranker on the same candidates reach a recall of 0.5 at five?

> Separate projects the ranker never sees from those it could have moved higher.

### Worked solution

Candidate recall is `4 / 10 = 0.4`. Precision at five is `3 / 5 = 0.6` and final recall is `3 / 10 = 0.3`. A perfect ordering can promote the fourth available relevant item, giving recall 0.4. The fifth relevant result needed for recall 0.5 is missing from the candidates. Improve retrieval coverage or expand the candidate budget before expecting the ranker to reach that target.
