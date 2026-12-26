"""Compare a single process with torchrun at constant global batch and update count.

python examples/distributed_fit.py
torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29547 examples/distributed_fit.py
torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29547 examples/distributed_fit.py --cuda
"""

import argparse
import os
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

GLOBAL_BATCH = 64


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda", action="store_true", help="One CUDA device per local rank"
    )
    args = parser.parse_args()
    local = int(os.environ.get("LOCAL_RANK", 0))
    size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if GLOBAL_BATCH % size:
        parser.error("Select a process count dividing 64")
    torch.set_num_threads(1)
    torch.manual_seed(4)
    device = torch.device("cuda", local) if args.cuda else torch.device("cpu")
    if args.cuda:
        torch.cuda.set_device(device)
    if size > 1:
        dist.init_process_group("nccl" if args.cuda else "gloo")
    try:
        # Same manifest on every rank. TensorDataset stands in for an indexed file.
        x = torch.randn(1152, 4)
        y = x @ torch.tensor([[1.0], [-2.0], [0.5], [3.0]]) + 0.1 * torch.randn(1152, 1)
        train = TensorDataset(x[:1024], y[:1024])
        sampler = DistributedSampler(train, num_replicas=size, rank=rank, seed=7)
        loader = DataLoader(train, batch_size=GLOBAL_BATCH // size, sampler=sampler)
        net = nn.Linear(4, 1).to(device)
        model = DDP(net, device_ids=[local] if args.cuda else None) if size > 1 else net
        optimizer = torch.optim.SGD(model.parameters(), lr=0.08)
        for epoch in range(5):
            sampler.set_epoch(epoch)
            if size > 1:
                dist.barrier()
            if args.cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            for a, b in loader:
                optimizer.zero_grad()
                error = model(a.to(device)) - b.to(device)
                error.square().mean().backward()
                optimizer.step()
            if args.cuda:
                torch.cuda.synchronize()
            elapsed = torch.tensor(time.perf_counter() - start, device=device)
            # Use disjoint validation rows and the unwrapped model to avoid
            # forward collectives for unequal evaluation workloads.
            with torch.no_grad():
                diff = net(x[1024 + rank :: size].to(device)) - y[
                    1024 + rank :: size
                ].to(device)
                stats = torch.stack(
                    [diff.square().sum(), diff.new_tensor(diff.numel())]
                )
                if size > 1:
                    dist.all_reduce(stats)
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                assert stats[1].item() == 128
                mse = (stats[0] / stats[1]).item()
                if rank == 0:
                    print(
                        f"epoch={epoch + 1} validation_mse={mse:.6f} training_rows_per_second={len(train) / elapsed.item():.0f}"
                    )
        assert mse < 0.05
    finally:
        if size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
