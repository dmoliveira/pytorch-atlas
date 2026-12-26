"""Teach an encoder and decoder to reverse a string

An encoder reads a sequence of three symbols. A decoder receives the encoder’s last hidden state and a start symbol. Its task is to emit the symbols in reverse order. Use two small GRUs and a fixed output length to isolate the encoder–decoder interface from the complexities of translation.

During teacher forcing, each decoder input after the start symbol is the previous correct target. At inference it is the previous prediction. Evaluate free-running exact matches on combinations withheld from training. An early error can alter every later input. Even flawless performance on the training strings does not prove the model learned a general reversing algorithm.

For an input [1, 2, 3], what should the three teacher-forced decoder inputs be if zero is the start symbol?

Use [0, 3, 2]. The desired output is [3, 2, 1]. Insert the start token and withhold the final answer when preparing decoder inputs.

Evaluate the held-out strings using the correct prefix at every step and compare the count of exact matches with free generation.

With deterministic greedy decoding the exact-match counts must agree. Before the first mistake both runs see the same prefix. After it the string is already incorrect. Token-level accuracy can still differ as later inputs diverge.

Why would feeding the current target token into its own decoder step be a problem?|It leaks the answer at training time|It doubles the number of classes|It makes the encoder deeper

Shifting the target by one position lets each prediction use only earlier symbols. The start token supplies the first input.

Sutskever, Vinyals & Le · Sequence to Sequence Learning with Neural Networks (2014)|https://arxiv.org/abs/1409.3215
"""

import itertools

import torch
from torch import nn

torch.set_num_threads(1)
torch.manual_seed(4)
all_x = torch.tensor(list(itertools.product([1, 2, 3], repeat=3)))
held = torch.arange(len(all_x)) % 5 == 0
x = all_x[~held]
target = x.flip(1)
embed = nn.Embedding(4, 8)
encoder, decoder = nn.GRU(8, 24, batch_first=True), nn.GRU(8, 24, batch_first=True)
read = nn.Linear(24, 4)
model = nn.ModuleList([embed, encoder, decoder, read])
opt = torch.optim.Adam(model.parameters(), lr=0.02)
teacher = torch.cat([torch.zeros_like(x[:, :1]), target[:, :-1]], dim=1)
for _ in range(180):
    _, state = encoder(embed(x))
    out, _ = decoder(embed(teacher), state)
    loss = nn.functional.cross_entropy(read(out).transpose(1, 2), target)
    opt.zero_grad()
    loss.backward()
    opt.step()


@torch.no_grad()
def reverse(src):
    _, state = encoder(embed(src))
    token = torch.zeros_like(src[:, :1])
    sequence = []
    for _ in range(src.shape[1]):
        out, state = decoder(embed(token), state)
        token = read(out).argmax(-1)
        sequence.append(token)
    return torch.cat(sequence, dim=1)


for subset in (x, all_x[held]):
    result = reverse(subset)
    hits = (result == subset.flip(1)).all(1).sum().item()
    print(
        "exact",
        hits,
        "/",
        len(subset),
        "example",
        subset[0].tolist(),
        "→",
        result[0].tolist(),
    )
    correct = subset.flip(1)
    shifted = torch.cat([torch.zeros_like(subset[:, :1]), correct[:, :-1]], dim=1)
    with torch.no_grad():
        _, state = encoder(embed(subset))
        out, _ = decoder(embed(shifted), state)
        forced = read(out).argmax(-1)
    assert torch.equal((result == correct).all(1), (forced == correct).all(1))
    print(
        "token hits, generated and teacher-forced",
        (result == correct).sum().item(),
        (forced == correct).sum().item(),
    )
