"""Retrieve passages with two towers

Give queries and passages separate encoders. During training each question scores every passage in its minibatch. Matching pairs lie on the diagonal, while other passages act as negatives. Once trained, the passage vectors can be computed offline and reused for many new searches.

Here each query and passage starts as a small bag of word counts. A learned projection bridges terms such as wheel and bicycle, which need not share a token. Train on four pairs, then deliberately reorder the passage cache. This tests retrieval and indexing on the training examples, without claiming language understanding.

After reordering the passage vectors, is the correct index still the same as the query row?

No. The scores refer to the reordered cache. Map a winning cache index through the order vector to recover the original passage ID.

Duplicate one passage and its query in the batch. What lower bound appears on the loss of either identical query with one designated correct column?

Two indistinguishable columns receive equal logits. The labeled column can get at most one half of the probability, so its loss is at least log(2). Deduplicate candidates or sum probability over all valid positives.

When does a cached passage index need rebuilding?|After updating the passage encoder|After changing only the display order of queries|After evaluating a new query with frozen weights

Passage vectors store previous encoder outputs. A changed document tower can make the cache inconsistent with the space used for training.

Karpukhin et al. · Dense Passage Retrieval (2020)|https://arxiv.org/abs/2004.04906
"""

import torch
from torch import nn

torch.manual_seed(6)
torch.set_num_threads(1)
queries = ["wheel pedal", "orbit planet", "bread dough", "lens light"]
docs = ["ride bicycle", "watch moon", "bake loaf", "focus camera"]


def bags(strings):
    vocab = sorted(set(" ".join(strings).split()))
    return torch.tensor(
        [[s.split().count(w) for w in vocab] for s in strings], dtype=torch.float32
    )


q, d = bags(queries), bags(docs)
query, document = nn.Linear(q.size(1), 4), nn.Linear(d.size(1), 4)
opt = torch.optim.Adam([*query.parameters(), *document.parameters()], lr=0.04)
for _ in range(100):
    scores = query(q) @ document(d).T
    loss = nn.functional.cross_entropy(scores, torch.arange(len(d)))
    opt.zero_grad()
    loss.backward()
    opt.step()
order = torch.tensor([2, 0, 3, 1])
with torch.no_grad():
    cache = document(d[order])
    row = (query(q) @ cache.T).argmax(1)
    for i, j in enumerate(order[row].tolist()):
        print(queries[i], "→", docs[j])
    assert torch.equal(order[row], torch.arange(4))
