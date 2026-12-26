"""Evaluate top-k retrieval

After removing previously seen items, rank the remaining catalog. For each user, recall at k measures what fraction of relevant held-out items appear in the first k positions. Precision at k measures the relevant fraction of those slots.

Two rankings may have equal recall even if one buries its best match. Reciprocal rank gives one over the position of the first hit, or zero for no hit. Report how many users have no held-out positives and how you handle them.

Remove the previously seen item before taking three results. Which IDs remain and at what rank does the first relevant item appear?

Removing item 1 shifts [3, 5, 4] into the first three places. Items 5 and 4 are relevant, with the first hit at rank 2. Precision and recall are both 2/3 here, while reciprocal rank is 1/2.

Swap the first and second eligible items. Which measures change for k = 3?

The top-three set stays fixed so precision and recall stay at 2/3. The first hit moves from second to first and reciprocal rank doubles.

Why exclude seen items in a discovery task?|They would occupy slots meant for new items|They have zero embeddings|They always reduce precision

Eligibility must reflect the product objective. Repeat-consumption products may need a different evaluation.

TorchMetrics · Retrieval precision at k|https://lightning.ai/docs/torchmetrics/stable/retrieval/precision.html
"""

ranked = [1, 3, 5, 4, 2, 6]
seen = {1}
relevant = {5, 4, 6}
k = 3
top = [i for i in ranked if i not in seen][:k]
hits = [j for j, i in enumerate(top, 1) if i in relevant]
print("precision", len(hits) / k, "recall", len(hits) / len(relevant))
print("reciprocal rank", 1 / hits[0] if hits else 0)
assert top == [3, 5, 4]
