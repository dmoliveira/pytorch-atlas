# What does the nearest-neighbor index actually return?

A course catalog holds a vector for each tutorial. A student submits a question and a separate encoder maps it into the same coordinate system. The search service must return the most relevant tutorial titles. Between a vector score and a displayed title are three decisions. Which metric defines a neighbor? Which entries were searched? How does a returned integer identify an actual tutorial?

Start with an exact index to establish a reference. FAISS `IndexFlatIP` stores full vectors and searches them by inner product. It scores every indexed entry for the query. Its value in a small experiment is a clear comparison point for any faster approximate method. Query and catalog vectors must use the same dimension and compatible encoders.

For cosine search, normalize the nonzero vectors on both sides before computing inner products. Keep the catalog row order or a durable mapping from row positions to application IDs. An index can provide perfectly accurate neighbors for the vectors it holds while the application assigns them incorrect names.

## Trace scores back to catalog IDs

A query points along `[1, 0]`. Four unit vectors are added in the order below. Their external IDs are chosen by the catalog database and have no numerical relationship to the insertion positions.

| Added row | Tutorial ID | Unit vector | Inner product |
| --- | --- | --- | --- |
| 0 | 204 | 0, 1 | 0 |
| 1 | 821 | 0.8, 0.6 | 0.8 |
| 2 | 106 | 1, 0 | 1 |
| 3 | 450 | −1, 0 | −1 |

An exact top-two search returns row positions 2 and 1 with scores 1 and 0.8. The application should display tutorials 106 and 821. Sorting the metadata by external ID after index construction changes the meaning of position 2. Keeping the mapping versioned with the vector index prevents this class of failure.

A flat scan over `N` rows of width `d` evaluates about `Nd` multiplications per query, plus additions and selection. Dense float32 storage uses `4Nd` bytes. The application also needs room for IDs, input batches, search results and temporary buffers.

### Quick check

How many bytes of raw float32 vector data do 5,000 tutorials with 64 coordinates each occupy?

> Multiply the row count by the dimension and by four bytes per coordinate.

**1280000** bytes. That is 1.28 decimal megabytes. The estimate excludes all index metadata and working memory.

## Verify the lab with an independent matrix product

The lab creates a thousand catalog rows of width sixteen and two queries. Converting them to float32 establishes the representation used in the comparison. `faiss.normalize_L2` modifies the supplied arrays in place. Copy the originals first if another experiment needs the unnormalized vectors.

`index.search(q, 3)` returns scores and row identifiers, each with shape `[2, 3]`. The reference multiplies `q @ x.T` to form all 2,000 scores, sorts each row and selects the last three in reverse order. The assertion compares scores within a tolerance for arithmetic differences. A tie can produce more than one valid ID order. Also verify that each returned ID actually retrieves a vector with the stated score.

## Reproduce a stale metadata lookup

Simulate exact retrieval with NumPy and reorder the metadata independently. Predict what the incorrect application will display for the highest-scoring row.

```python
import numpy as np

items = np.array([[0., 1.], [.8, .6], [1., 0.], [-1., 0.]])
catalog = np.array([204, 821, 106, 450])
q = np.array([1., 0.])
scores = items @ q
rows = np.argsort(-scores)[:2]
correct = catalog[rows]
stale = np.sort(catalog)[rows]
print(rows.tolist(), correct.tolist(), stale.tolist())
assert correct.tolist() == [106, 821]
assert stale.tolist() == [450, 204]
np.testing.assert_allclose(items[rows] @ q, [1., .8])
```

The incorrectly displayed first tutorial is 450. Its real vector points in the opposite direction from the query. The numerical score check still passes because it examines the correct row in the vector array. Add an end-to-end test that starts with a known query and ends with an expected application ID.

## Assess a faster index

For one query, an exact reference returns IDs `[7, 3, 9, 1, 4]`. A proposed approximate index returns `[7, 5, 3, 8, 4]` in half the time. Compute recall against the exact top five. What else would you measure before deploying it?

> Count distinct IDs in both sets. Retrieval fidelity and relevance to the user are separate questions.

### Worked solution

The overlap contains 7, 3 and 4. Recall against the exact reference is `3 / 5 = 0.6`. Repeat over representative queries, record latency percentiles at realistic concurrency and check build time, memory and update cost. Score both lists against independent relevance judgments too. Exact search can faithfully return poor matches from a weak encoder. An approximate method can lose exact neighbors yet preserve task quality when many candidates are interchangeable.
