"""Time completed GPU work

A host timer can stop while a GPU is still executing queued kernels. Warm up first, synchronize immediately before timing, execute a group of operations and synchronize before reading elapsed time. Divide by the number of operations.

This benchmark measures warm matrix multiplication with inputs already on the chosen device. It excludes loading, host transfers and preprocessing. Report median and spread across repetitions and benchmark the end-to-end path separately.

How many matrix products contribute to the seven timing samples? Why place synchronization before the first clock reading?

Each timed interval contains 20 products, so 140 products contribute. The five warm-up products are excluded. Synchronizing before the clock prevents earlier queued work from being charged to the measured interval. Synchronizing afterward waits for completion.

Measure widths 64 and 1024 on CPU and any available accelerator. Add a CPU copy on every iteration. Where does it hurt most?

A copy forces results to become available to the host and moves data. The slowdown depends on transfer volume, launch cost and device. Report both timings with units.

What does a final synchronization include?|Completion of pending device work|Only Python dispatch time|The next epoch

Without the synchronization a host stopwatch can miss queued work.

PyTorch · CUDA asynchronous execution and timing|https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution
"""

import os
import statistics
import time

import torch

auto = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
device = torch.device(os.getenv("ATLAS_DEVICE", auto))


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


x = torch.randn(256, 256, device=device)
for _ in range(5):
    out = x @ x
times = []
for _ in range(7):
    sync()
    start = time.perf_counter()
    for _ in range(20):
        out = x @ x
    sync()
    times.append((time.perf_counter() - start) * 1000 / 20)
print(device, "ms per product", statistics.median(times), min(times), max(times))
