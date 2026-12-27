"""Train a miniature language model

Run with Python and the course requirements. Use --reveal after your prediction.
https://dmoliveira.github.io/pytorch-atlas/#project/language
"""

import torch
from torch import nn
from torch.nn import functional as F

PAD = 8


def sequences():
    train, valid = [], []
    for start in range(8):
        for step in range(1, 5):
            if step == (start + 1) % 4 + 1:
                continue  # Reserved for a later, frozen evaluation.
            split = valid if step == start % 4 + 1 else train
            for length in (5, 7, 9):
                row = [(start + step * i) % 8 for i in range(length)]
                split.append(row + [PAD] * (9 - length))
    return torch.tensor(train), torch.tensor(valid)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(9, 16, padding_idx=PAD)
        self.position = nn.Embedding(8, 16)
        self.block = nn.TransformerEncoderLayer(16, 4, 32, dropout=0, batch_first=True)
        self.head = nn.Linear(16, 8)

    def forward(self, tokens):
        positions = torch.arange(tokens.shape[1])
        hidden = self.words(tokens) + self.position(positions)
        future = positions[None, :] > positions[:, None]
        return self.head(
            self.block(hidden, src_mask=future, src_key_padding_mask=tokens == PAD)
        )


def study():
    torch.set_num_threads(1)
    torch.manual_seed(51)
    train, valid = sequences()
    x, y = train[:, :-1], train[:, 1:]
    model = Decoder().double()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(180):
        opt.zero_grad()
        loss = F.cross_entropy(model(x).transpose(1, 2), y, ignore_index=PAD)
        loss.backward()
        opt.step()
    count = torch.ones(8, 8, dtype=torch.float64)
    keep = y != PAD
    count += torch.bincount(8 * x[keep] + y[keep], minlength=64).view(8, 8)
    probs = count / count.sum(1, keepdim=True)

    prefix, target = valid[:, :-1], valid[:, 1:]
    with torch.inference_mode():
        model.eval()
        train_loss = F.cross_entropy(model(x).transpose(1, 2), y, ignore_index=PAD)
        print("Training nats per token", round(train_loss.item(), 4))
        logits = model(prefix)
        changed = prefix.clone()
        changed[:, 3] = (changed[:, 3] + 1) % 8
        torch.testing.assert_close(model(changed)[:, :3], logits[:, :3])
        net_loss = F.cross_entropy(
            logits.transpose(1, 2), target, ignore_index=PAD, reduction="none"
        )
        bigram_loss = -probs[prefix.clamp_max(7), target.clamp_max(7)].log()
        # With two known symbols the analytical rule recovers the step.
        rule = (2 * prefix[:, 1:] - prefix[:, :-1]) % 8
        assert torch.equal(
            rule[target[:, 1:] != PAD], target[:, 1:][target[:, 1:] != PAD]
        )
        oracle_loss = torch.zeros_like(net_loss)
        oracle_loss[:, 0] = torch.log(torch.tensor(4.0, dtype=net_loss.dtype))
        positions = torch.arange(prefix.size(1))
        assert int((target != PAD).sum()) == 144
        groups = [positions == 0, positions == 1, positions >= 2, positions >= 0]
        rows = []
        for name, group in zip(["First", "Second", "Later", "All"], groups):
            active = (target != PAD) & group
            values = [
                t[active].mean().item() for t in (bigram_loss, net_loss, oracle_loss)
            ]
            rows.append([name, *values])
    answer = rows[3][2] - rows[3][3]
    return rows, answer


if __name__ == "__main__":
    import sys

    if "--json" in sys.argv:
        import json
        from contextlib import redirect_stdout

        with redirect_stdout(sys.stderr):
            rows, answer = study()
        print(json.dumps([rows, answer], allow_nan=False))
    else:
        rows, answer = study()
        print("Mean negative log likelihood (nats per token) · Lower is better")
        print("Target position | Bigram | Decoder | Grammar")
        for row in rows:
            print(row[0], *(round(x, 4) for x in row[1:]), sep=" | ")
        if "--reveal" in sys.argv:
            print("Check", answer)
