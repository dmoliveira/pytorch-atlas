# Scale one training job

Two CPU workers run the same number of updates as a single process. They agree with each other, yet their validation error drifts away from the reference. Find out whether the two jobs are optimizing the same objective before measuring speed.

## Match the global batch

Each update uses 32 examples with four input features. The target is a linear function with coefficients `[1, −2, 0.5, 3]`. Add an offset of 1.5 to the first six targets in each batch. The model has no input that marks this group. Its learned intercept depends on the relative weight assigned to those examples.

The single process computes mean squared error across all 32 rows. In the distributed job, rank zero receives the six shifted rows and rank one receives the other 26. Each replica computes its local mean. DistributedDataParallel averages the gradients of those two means, so the shifted group supplies half the update instead of six thirty-seconds.

For example, suppose the mean derivative of the loss with respect to the bias is −3 on rank zero and 0 on rank one. The average of local means is −1.5. The full-batch derivative is `(6 × (−3) + 26 × 0) / 32 = −0.5625`. A single synchronization can therefore move both replicas together in the wrong proportion.

## Run a matched training loop

Generate twelve training batches, one validation batch and one reserved batch. Initialize all weights and the bias to zero. Use SGD with learning rate 0.08 and momentum 0.5. Compare the reference with two Gloo runs with two processes each. The first uses ordinary local means. The second multiplies each local loss by `2 × local_count / 32` before backward.

The program checks all four weights, the bias and validation error after every update. Run it as a file so the two workers can import its definitions. The notebook launches that file in a subprocess. The measured wall time covers only the training steps and varies by machine.

```python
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
```

Validation mean squared error · Lower is better

| Update | Single process | Local means | Weighted means |

## Audit the parameter trajectory

After twelve steps the single process and the weighted job both reach a validation error near 0.3665. The unweighted job reaches about 0.6778. The earlier steps already differ. Checking every update makes it possible to locate the first disagreement before momentum carries it further into training.

The correction changes the contribution of each example. On rank zero, the coefficient on one local derivative becomes `(1/2) × (2 × 6/32) × (1/6) = 1/32`. The same cancellation works for rank one. This arithmetic assumes an ordinary mean over examples. For a token loss, use the number of valid tokens instead.

Both ranks run the validation calculation on the same 32 examples. Only rank zero writes the result. A larger system should split validation without duplicating rows and aggregate the sums and counts. The maximum training duration across ranks describes how long the slowest worker took. A single tiny run gives a poor estimate of the speedup on a larger job.

## Calculate rank one’s multiplier

What factor should rank one multiply its local mean loss by before distributed averaging? Give the exact value or an equivalent fraction.

> Rank one owns 26 examples. DDP divides the synchronized sum of gradients by two.

**1.625** is the multiplier. The factor is `2 × 26 / 32 = 13 / 8`. Rank zero uses `2 × 6 / 32 = 3 / 8`. Their multipliers sum to two, which compensates for averaging over two replicas.

## Trace the first step

Write out the two derivatives for the bias on the first training batch. Derive the single-process gradient and predict the new bias from a zero start. Print the actual bias after one update in all three runs.

Explain why momentum has no earlier update to carry into this first step. Check the factor that changes when the shifted group moves to rank one.

## Construct a matched manifest

Attach a unique ID to each example. Have both ranks record which IDs enter each update and compare their union with the reference batch. Check both coverage and duplicates before comparing parameter values.

Try an equal split and a second unequal split. Keep the total batch size fixed and update the normalization rule to use the actual local counts.

## Verify optimizer state

Record the momentum buffer for each parameter after every update. Compare the weighted and single-process paths with a numerical tolerance appropriate for the chosen dtype.

As a deliberately faulty variant, reset the optimizer between updates. Find the first step where that variant diverges. Distinguish its signature from an incorrect loss denominator.

## Time a useful workload

Choose a larger feature dimension and a fixed global batch size. Warm up both implementations, then alternate the order of at least five timed pairs. Record wall time, training rows per second and validation error for each pair.

Report speedup as single-process time divided by distributed time. Divide speedup by the number of workers for parallel efficiency. Include startup separately and describe your synchronization points.

## Test an imbalance

Give one worker a deliberately slow input stream. Measure time waiting for input, local compute and synchronization. Keep the examples and update schedule matched across both cases.

If a suitable GPU pair is available, repeat with synchronized GPU timings and a suitable backend. Otherwise vary CPU thread counts. Show which change affects the slowest worker and whether the gradient check still passes.

## Present the scaling evidence

Freeze the configuration and evaluate the fourteenth batch once. Report the final validation and reserved errors, the largest parameter discrepancy and the matched timing results.

Give a partner the launch command, the rank assignments and a saved first-step trace. Ask them to reproduce your single-process comparison and explain which of your conclusions depends on the hardware.
