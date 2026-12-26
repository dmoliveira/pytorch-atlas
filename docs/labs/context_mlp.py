"""Make a neural language model remember

Does memory help when the final letter is ambiguous? Build names with a hidden rule. After mi the next letter is r. After ni it is v. Both prefixes end in i. A one-letter model must split its probability, while a two-letter context can distinguish the prefixes.

Look up a short embedding for each context character. Flatten in chronological order, transform with a hidden layer and predict the next character. Hold out complete names before extracting training windows. We measure the specific ambiguous step separately because other positions in the held-out names include genuinely unfamiliar combinations.

For training names mira, miro, niva and nivo, what is the best possible accuracy at that ambiguous step given only i?

Half. The four names contain two examples of i followed by r and two followed by v. Any single deterministic guess can match at most two of them.

Swap the two characters in each test context without retraining. Explain any failure of the longer model.

The two positions occupy different columns after flattening. Reversing the context changes its meaning and creates prefixes missing from training. Position-aware features need consistent ordering at inference.

What would averaging the two embeddings lose?|The distinction between mi and im|The embedding width|The vocabulary size

A mean is invariant to order. Concatenating features keeps the two positions separate.

Bengio et al. · A Neural Probabilistic Language Model (2003)|https://www.jmlr.org/papers/v3/bengio03a.html
"""

import torch
from torch import nn

vocab = ".aimnorv"


def windows(names, size):
    rows = []
    for name in names.split():
        ids = [0] * size + [vocab.index(c) for c in name + "."]
        rows.extend(ids[i - size : i + 1] for i in range(size, len(ids)))
    data = torch.tensor(rows)
    return data[:, :-1], data[:, -1]


for size in (1, 2):
    torch.manual_seed(2)
    x, y = windows("mira miro niva nivo", size)
    test, labels = windows("miri nivi", size)
    model = nn.Sequential(
        nn.Embedding(len(vocab), 4),
        nn.Flatten(),
        nn.Linear(4 * size, 16),
        nn.Tanh(),
        nn.Linear(16, len(vocab)),
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.04)
    for _ in range(120):
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        after_prefix = model(test)[2::5]
        hits = (after_prefix.argmax(1) == labels[2::5]).sum().item()
        print("history", size, "correct third letters", hits, "/ 2")
        assert hits == size
