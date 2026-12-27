"""Scale one training job

Run with Python and the course requirements. Use --reveal after your prediction.
https://dmoliveira.github.io/pytorch-atlas/#project/scaling
"""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


def dataset():
    gen = torch.Generator().manual_seed(21)
    x = torch.randn(14, 32, 4, dtype=torch.float64, generator=gen)
    shift = torch.zeros_like(x[..., :1])
    shift[:, :6] = 1.5
    y = x @ x.new_tensor([[1], [-2], [0.5], [3]]) + shift
    return x, y


def fit(rank, weighted):
    torch.set_num_threads(1)
    x, y = dataset()
    layer = nn.Linear(4, 1, dtype=x.dtype)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
    model = layer if rank is None else DDP(layer)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.08, momentum=0.5)
    part = {None: slice(None), 0: slice(0, 6), 1: slice(6, 32)}[rank]
    if rank is not None:
        dist.barrier()
    seconds = 0
    history = []
    for features, targets in zip(x[:12], y[:12]):
        started = perf_counter()
        optimizer.zero_grad()
        residual = model(features[part]) - targets[part]
        loss = residual.square().mean()
        if weighted:
            loss = loss * (2 * len(residual) / len(features))
        loss.backward()
        optimizer.step()
        seconds += perf_counter() - started
        with torch.no_grad():
            error = (layer(x[12]) - y[12]).square().mean().item()
            history.append([error, *layer.weight.flatten().tolist(), layer.bias.item()])
    if rank is not None:
        worst = torch.tensor(seconds, dtype=torch.float64)
        dist.all_reduce(worst, op=dist.ReduceOp.MAX)
        seconds = worst.item()
    if rank in (None, 0):
        label = "Weighted" if weighted else "Local means"
        if rank is None:
            label = "Single"
        print(label, "training seconds", round(seconds, 5), file=sys.stderr)
    return history


def worker(rank, init, result):
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2)
    try:
        naive, corrected = fit(rank, False), fit(rank, True)
        if rank == 0:
            Path(result).write_text(json.dumps([naive, corrected]))
    finally:
        dist.destroy_process_group()


def study():
    reference = fit(None, False)
    with TemporaryDirectory() as folder:
        init = (Path(folder) / "group").as_uri()
        result = Path(folder) / "output.json"
        torch.multiprocessing.spawn(worker, (init, result), nprocs=2)
        naive, corrected = json.loads(result.read_text())
    torch.testing.assert_close(
        torch.tensor(reference, dtype=torch.float64),
        torch.tensor(corrected, dtype=torch.float64),
        atol=1e-12,
        rtol=1e-12,
    )
    assert abs(naive[0][-1] - reference[0][-1]) > 0.01
    histories = [reference, naive, corrected]
    rows = [
        [str(step), *[h[step - 1][0] for h in histories]] for step in (1, 2, 4, 8, 12)
    ]
    answer = 2 * 26 / 32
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
        print("Validation mean squared error · Lower is better")
        print("Update | Single process | Local means | Weighted means")
        for row in rows:
            print(row[0], *(round(x, 4) for x in row[1:]), sep=" | ")
        if "--reveal" in sys.argv:
            print("Check", answer)
