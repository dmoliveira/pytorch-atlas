"""Train a pocket GPT to copy a bit

A message begins with a random bit, continues with three unrelated bits, then repeats the first bit. A model reading only the immediately preceding bit cannot reliably predict the last one. Train a decoder with token and position embeddings, masked attention, two residual paths and a vocabulary head.

Train on all sixteen possible prefixes. Targets are shifted one step left relative to the inputs. The three distractors are unpredictable on this balanced table, so even a perfect copier pays for three uncertain predictions. The final score tests a learned rule on the enumerated inputs. It says nothing about longer sequences or natural-language fluency.

Predict the best possible mean loss over four positions if the last prediction is perfect and the first three remain fair coins.

Each fair bit contributes log(2) nats. The mean approaches 3 log(2) / 4, about 0.5199. The final prediction contributes zero in this limit.

Replace the last label with the most recent bit. Which model could now solve that step without attention? Compare final-position accuracy and per-position losses.

A two-row transition table can copy the immediate predecessor at that position. A separate position indicator lets it predict uniform probabilities at earlier positions. Inspect each position because the aggregate minimum remains three quarters of log(2) nats.

Why is a mean loss close to 0.52 compatible with perfect last-bit accuracy?|Three of the four targets remain random|Every label is shifted incorrectly|The vocabulary has 52 tokens

Three fair bits cost 3 log(2) nats. Spread across four predictions this contributes about 0.5199 even with no final error.

Andrej Karpathy · nanoGPT|https://github.com/karpathy/nanoGPT
"""

import itertools

import torch
from torch import nn
from torch.nn import functional as F


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(2, 16)
        self.position = nn.Embedding(4, 16)
        self.norm1, self.norm2 = nn.LayerNorm(16), nn.LayerNorm(16)
        self.attn = nn.MultiheadAttention(16, 2, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16))
        self.out = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, 2))

    def forward(self, ids):
        t = ids.shape[1]
        x = self.token(ids) + self.position(torch.arange(t, device=ids.device))
        h = self.norm1(x)
        forbidden = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
        x = x + self.attn(h, h, h, attn_mask=forbidden, need_weights=False)[0]
        return self.out(x + self.ff(self.norm2(x)))


torch.manual_seed(12)
torch.set_num_threads(1)
x = torch.tensor(list(itertools.product(range(2), repeat=4)))
target = torch.cat([x[:, 1:], x[:, :1]], dim=1)
model = Decoder()
opt = torch.optim.AdamW(model.parameters(), lr=0.008)
for step in range(201):
    logits = model(x)
    loss = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
    if step in (0, 50, 200):
        print(step, "nats per position", [round(v, 3) for v in loss.mean(0).tolist()])
    if step == 200:
        break
    opt.zero_grad()
    loss.mean().backward()
    opt.step()
correct = (logits[:, -1].argmax(-1) == x[:, 0]).sum().item()
print("copied", correct, "/ 16")
assert correct == 16 and 0.51 < loss.mean().item() < 0.54
