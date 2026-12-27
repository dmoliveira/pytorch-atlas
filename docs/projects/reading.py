"""Recommend a reading list

Run with Python and the course requirements. Use --reveal after your prediction.
https://dmoliveira.github.io/pytorch-atlas/#project/reading
"""

import torch
from torch import nn
from torch.nn import functional as F


def reading_log():
    # Simulate 90 readers and six topics with 12 books each.
    rng = torch.Generator().manual_seed(81)
    topic = torch.arange(72) // 12
    events = []
    for user in range(90):
        interest = torch.where(topic == user % 6, 10.0, 1.0)
        traffic = 1.0 / (1 + torch.arange(72) % 12)
        events.append(torch.multinomial(interest * traffic, 6, generator=rng))
    return topic, torch.stack(events)


def study():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    topic, log = reading_log()
    history = log[:72, :4]
    target = torch.cat([log[:72, 4], log[72:, 0]])
    assert (log.sort(1).values.diff(dim=1) > 0).all()
    seen = F.one_hot(history, len(topic)).sum(1).bool()
    popularity = seen.sum(0).float().expand(len(log), -1)

    # Each observed interaction receives equal weight. All books compete.
    user, book = nn.Embedding(len(history), 8), nn.Embedding(len(topic), 8)
    opt = torch.optim.Adam([*user.parameters(), *book.parameters()], lr=0.04)
    for _ in range(100):
        logits = user.weight @ book.weight.T
        objective = -logits.log_softmax(1).gather(1, history).mean()
        penalty = user.weight.square().mean() + book.weight.square().mean()
        opt.zero_grad()
        (objective + 0.03 * penalty).backward()
        opt.step()

    with torch.inference_mode():
        factors = user.weight @ book.weight.T
        tags = F.one_hot(topic, 6).float()
        content = tags[history].mean(1) @ tags.T
        # For readers without a history, both personalized methods fall back.
        scores = [
            popularity,
            torch.cat([factors, popularity[72:]]),
            torch.cat([content, popularity[72:]]),
        ]
        excluded = torch.zeros_like(popularity, dtype=torch.bool)
        excluded[:72] = seen
        hits = []
        for score in scores:
            ranking = score.masked_fill(excluded, -torch.inf).argsort(
                dim=1, descending=True, stable=True
            )
            assert not excluded.gather(1, ranking[:, :10]).any()
            hits.append(ranking[:, :10] == target[:, None])
        found = torch.stack(hits, dim=0)
    rows = [
        [f"Known · {k}", *found[:, :72, :k].sum((1, 2)).tolist()] for k in (1, 5, 10)
    ]
    rows.append(["New · 10", *found[:, 72:].sum((1, 2)).tolist()])
    assert rows[-1][1] == rows[-1][2] == rows[-1][3]
    answer = (rows[2][2] - rows[2][1]) * 100 / 72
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
        print("Readers with a hit · 72 known readers or 18 new readers")
        print("Group · List size | Popularity | Factors | Topics")
        for row in rows:
            print(row[0], *(round(x, 4) for x in row[1:]), sep=" | ")
        if "--reveal" in sys.argv:
            print("Check", answer)
