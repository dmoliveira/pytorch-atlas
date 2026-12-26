"""Run two real DDP processes

DistributedDataParallel synchronizes gradients during backward. Each process runs an optimizer step on its own parameters. Equal local batch sizes and mean losses make the average rank gradient equal to the full-batch mean gradient.

This CPU lab uses two Gloo processes and a temporary file for rendezvous. Each rank sees two rows. At weight zero the mean derivative over x = 1, 2, 3, 4 for target 2x is −30. A step of 0.01 should yield 0.3 on both replicas.

For w = 0 and target 2x, compute the local mean gradient on each rank. What is the first synchronized weight?

Each row contributes −4x² before averaging. The pairs [1, 2] and [3, 4] give local means −10 and −50. DDP averages them to −30. Subtracting 0.01 × (−30) moves both copies of w to 0.3.

Change the local targets to 3x on both ranks. Derive the new one-step weight and update the assertion.

The mean of x squared is 7.5. The gradient is −6 × 7.5 = −45 and the new weight is 0.45. For GPUs use one local process per device, the local rank and an appropriate backend such as NCCL.

What does DDP communicate during ordinary backward?|Gradients|All raw input examples|The Python source code

Each replica evaluates its own input and participates in matching gradient reductions.

PyTorch · Distributed data parallel training|https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def train(rank, uri):
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2)
    try:
        net = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(net.weight)
        ddp = DistributedDataParallel(net)
        x = torch.arange(1.0, 5.0).view(-1, 1).chunk(2)[rank]
        opt = torch.optim.SGD(ddp.parameters(), lr=0.01)
        (ddp(x) - 2 * x).square().mean().backward()
        opt.step()
        print(rank, net.weight.item())
        torch.testing.assert_close(net.weight, torch.tensor([[0.3]]))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        uri = (Path(tmp) / "init").as_uri()
        torch.multiprocessing.spawn(train, args=(uri,), nprocs=2)
