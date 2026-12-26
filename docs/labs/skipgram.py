"""Teach a word to predict its neighbors

Two words appear in similar surroundings even if they never appear together. A skip-gram model represents center words and context words with separate vectors. Increase the dot product for observed pairs and lower it for sampled alternatives. This turns a large prediction problem into a collection of binary comparisons.

Use six invented two-word fragments and a tiny, explicit negative sampler. For clarity it draws one unrelated context from the other topic for each observed pair. This is a controlled demonstration with known topic groups. In a large unlabeled corpus the noise distribution is usually estimated from word frequencies and may include accidental positives.

What signs should the dot products have for “drum beat” and “drum orbit” after training?

Expect a positive score for drum and beat. Drum and orbit form a sampled negative and should receive a negative score.

Allow negative draws from all four contexts. Can a training pair receive opposing instructions?

Yes. A sampled negative may also be an observed context. In that case both terms affect the learned score. The optimum depends on the ratio of positive to negative occurrences, so even familiar words can have modest scores.

Why keep separate center and context embedding tables?|The two roles can have different statistics|It forces both tables to be equal|It makes the objective independent of words

One table supplies queries and the other supplies candidates. Their dot product models a directional co-occurrence score.

Mikolov et al. · Distributed Representations of Words and Phrases (2013)|https://arxiv.org/abs/1310.4546
"""

import torch
from torch import nn
from torch.nn.functional import logsigmoid

torch.manual_seed(6)
torch.set_num_threads(1)
centers = ["drum", "bass", "moon", "star"]
contexts = ["beat", "sound", "orbit", "sky"]
pairs = torch.tensor([[0, 0], [0, 1], [1, 0], [2, 2], [2, 3], [3, 3]])
u, v = pairs.T
src, dst = nn.Embedding(4, 3), nn.Embedding(4, 3)
opt = torch.optim.Adam([src.weight, dst.weight], lr=0.05)
for _ in range(120):
    neg = (1 - v // 2) * 2 + torch.randint(2, v.shape)
    positive = (src(u) * dst(v)).sum(1)
    negative = (src(u) * dst(neg)).sum(1)
    loss = -(logsigmoid(positive) + logsigmoid(-negative)).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
scores = (src.weight @ dst.weight.T).detach()
print("context columns", contexts)
for word, row in zip(centers, scores):
    print(word, [round(a, 1) for a in row.tolist()])
assert scores[0, 0] > 0 > scores[0, 2]
