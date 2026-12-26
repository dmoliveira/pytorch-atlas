"""Train a small causal transformer to continue arithmetic patterns in a toy alphabet.

Each sequence advances by a constant step modulo 8. Hold out *pairs* of
(start, step). Which combinations are hard? Try withholding an entire step
instead. Run with Python 3.11+ and PyTorch, no data download.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

VOCAB = 8
CONTEXT = 12


class Decoder(nn.Module):
    def __init__(self, local):
        super().__init__()
        self.local = local
        self.words = nn.Embedding(VOCAB, 32)
        self.positions = nn.Embedding(CONTEXT, 32)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True)
                for _ in range(2)
            ]
        )
        self.head = nn.Linear(32, VOCAB)

    def forward(self, x):
        length = x.size(1)
        time = torch.arange(length, device=x.device)
        h = self.words(x)
        if not self.local:
            h = h + self.positions(time)
        # This high-level Boolean mask uses True for forbidden positions.
        future = time[None, :] > time[:, None]
        if self.local:
            # A local, position-independent alternative for this stationary grammar.
            # Each layer may read only its current and immediately preceding token.
            future = future | (time[None, :] < time[:, None] - 1)
        for layer in self.blocks:
            h = layer(h, src_mask=future)
        return self.head(h)


def loss(model, rows):
    logits = model(rows[:, :-1])
    targets = rows[:, 1:]
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


def run(local):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    train, valid = [], []
    for start in range(VOCAB):
        for step in (1, 2, 3):
            seq = (start + step * torch.arange(CONTEXT + 1)) % VOCAB
            # Keep at least one example of every step in training.
            (valid if start == step else train).append(seq)
    train, valid = torch.stack(train), torch.stack(valid)
    print(
        "Local attention without positions"
        if local
        else "Full attention with positions"
    )
    model = Decoder(local)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    initial = loss(model, train).item()
    for epoch in range(120):
        objective = loss(model, train)
        optimizer.zero_grad()
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (epoch + 1) % 30 == 0:
            with torch.inference_mode():
                model.eval()
                val = loss(model, valid).item()
                print(
                    f"{epoch + 1:3d} training loss {loss(model, train).item():.3f} validation loss {val:.3f} perplexity {math.exp(val):.2f}"
                )
                model.train()
    model.eval()
    with torch.inference_mode():
        assert loss(model, train).item() < initial
        # Corrupt the suffix. Queries before it must produce identical scores.
        probe = valid[:, :-1].clone()
        old = model(probe)
        probe[:, 5:] = (probe[:, 5:] + 1) % VOCAB
        torch.testing.assert_close(old[:, :5], model(probe)[:, :5])
        generated = valid[:, :3]
        for _ in range(CONTEXT - 2):
            token = model(generated)[:, -1].argmax(-1, keepdim=True)
            generated = torch.cat([generated, token], dim=1)
        for target, pred in zip(valid, generated):
            print("target", target.tolist(), "greedy", pred.tolist())
        print(
            "suffix accuracy", (valid[:, 3:] == generated[:, 3:]).float().mean().item()
        )


if __name__ == "__main__":
    run(local=False)
    run(local=True)
