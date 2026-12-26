"""A complete small causal language model, from original data to greedy decoding.

    python examples/character_gpt.py
    python examples/character_gpt.py --steps 400 --report runs/character-study.json

A teaching exercise inspired by Andrej Karpathy's Neural Networks: Zero to Hero
and the decoder in Attention Is All You Need. No downloads or pretrained weights.
A fixed validation set is monitored during training. Use a new split for final
evaluation after tuning the model. All data and model creation happen on CPU.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

SITES = ("bridge", "river", "tower", "oak", "lake", "gate")
COLORS = ("red", "gold", "blue", "green", "pink", "black")
SOUNDS = {
    "owl": "hoot",
    "cat": "meow",
    "frog": "croak",
    "bee": "buzz",
    "dog": "woof",
    "duck": "quack",
}
PAD, START, STOP = "_", "^", "\n"


def make_examples():
    # A held-out color–animal pair never occurs in training, in any location.
    # Every individual animal, sound, location and color is familiar.
    train, valid = [], []
    for i, color in enumerate(COLORS):
        for j, (animal, sound) in enumerate(SOUNDS.items()):
            for site in SITES:
                prefix = f"by the {site}, a {color} {animal} calls "
                sample = (prefix, f"{sound} {sound}.")
                (valid if i == j else train).append(sample)
    assert set(train).isdisjoint(valid)
    return train, valid


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.mix = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.Linear(width, 3 * width), nn.GELU(), nn.Linear(3 * width, width)
        )

    def forward(self, x):
        batch, steps, width = x.shape
        parts = self.qkv(self.norm1(x)).chunk(3, -1)
        q, k, v = [z.view(batch, steps, self.heads, -1).transpose(1, 2) for z in parts]
        messages = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.mix(messages.transpose(1, 2).reshape(batch, steps, width))
        return x + self.ff(self.norm2(x))


class CharacterGPT(nn.Module):
    def __init__(self, vocab_size, width=48, heads=4, depth=2, context=64):
        super().__init__()
        self.tokens = nn.Embedding(vocab_size, width)
        self.positions = nn.Embedding(context, width)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(depth)))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab_size))

    def forward(self, ids):
        position = torch.arange(ids.size(1), device=ids.device)
        x = self.tokens(ids) + self.positions(position)
        return self.readout(self.blocks(x))


def loss(logits, target):
    # All padding is on the right. Causality prevents it influencing real tokens.
    return F.cross_entropy(logits.transpose(1, 2), target, ignore_index=0)


def run(steps=400, seed=13, *, on_fit=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    training, validation = make_examples()
    text = "".join(p + r for p, r in training)
    alphabet = PAD + START + STOP + "".join(sorted(set(text)))
    vocab = len(alphabet)

    def encode(s):
        return torch.tensor([alphabet.index(c) for c in s])

    def batch(examples):
        rows = [encode(START + p + r + STOP) for p, r in examples]
        data = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0)
        return data[:, :-1], data[:, 1:]

    x, y = batch(training)
    test, truth = batch(validation)
    assert x.size(1) <= 64 and test.size(1) <= 64

    # Context length one, additive smoothing. The same positions and alphabet
    # are scored by both models, including the end-of-line target.
    seen = y != 0
    counts = torch.bincount((x[seen] * vocab + y[seen]), minlength=vocab * vocab).view(
        vocab, vocab
    )
    bigram = (counts.float() + 0.1).log()
    reference = loss(bigram[test], truth).item()
    model = CharacterGPT(vocab)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    print(
        "train lines",
        len(x),
        "validation lines",
        len(test),
        "bigram nats",
        round(reference, 4),
        flush=True,
    )

    @torch.no_grad()
    def complete(prefix):
        ids = encode(START + prefix).unsqueeze(0)
        result = ""
        for _ in range(18):
            logits = model(ids)[0, -1].clone()
            # PAD and START serve as controls, never as generated text.
            logits[:2] = -torch.inf
            token = logits.argmax().item()
            if alphabet[token] == STOP:
                return result
            result += alphabet[token]
            ids = torch.cat([ids, torch.tensor([[token]])], dim=1)
        return result + "…"

    # A perturbation in the future may never change earlier distributions.
    trial = test[:2].clone()
    with torch.no_grad():
        original = model(trial)
        trial[:, 12:] = 0
        torch.testing.assert_close(model(trial)[:, :12], original[:, :12])

    history = []
    for step in range(steps + 1):
        if step in {0, steps} or step % max(1, steps // 10) == 0:
            model.eval()
            with torch.no_grad():
                val = loss(model(test), truth).item()
                fit = loss(model(x), y).item()
                assert math.isfinite(val) and math.isfinite(fit)
                history.append(
                    dict(
                        step=step,
                        train=round(fit, 5),
                        validation=round(val, 5),
                        sample=complete(validation[0][0]),
                    )
                )
                print(
                    f"step {step:4}  train {fit:.4f}  validation {val:.4f}  {history[-1]['sample']!r}",
                    flush=True,
                )
        if step == steps:
            break
        model.train()
        ids = torch.randint(len(x), (24,))
        cost = loss(model(x[ids]), y[ids])
        opt.zero_grad()
        cost.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    if on_fit is not None:
        on_fit(model, alphabet, [p for p, _ in validation])
    samples = [dict(prompt=p, target=r, generated=complete(p)) for p, r in validation]
    hits = sum(s["target"] == s["generated"] for s in samples)
    print("exact greedy completions", hits, "/", len(samples))
    return dict(
        seed=seed,
        steps=steps,
        parameters=sum(p.numel() for p in model.parameters()),
        training=len(x),
        validation=len(test),
        bigram=round(reference, 5),
        history=history,
        completions=samples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    report = run(args.steps, args.seed)
    if args.report:
        args.report.parent.mkdir(exist_ok=True, parents=True)
        with args.report.open("x") as file:
            json.dump(report, file, indent=2, ensure_ascii=False)
            file.write("\n")
