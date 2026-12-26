# When did the matrix multiplication finish?

You place a timer around a GPU matrix multiplication. It reports a few microseconds. A later line that prints one result takes several milliseconds. A plausible explanation is that the first line submitted work to an accelerator queue and the second needed the result on the host. The waiting time appeared beside the operation that required completion.

Three quantities often get conflated. Submission time measures how long the host takes to issue a request. Completed latency measures elapsed time until the requested result is ready. Throughput measures completed units per time over a stream of work. Choose which one matters before writing the benchmark.

For a host-clock measurement of completed accelerator work, wait for pending work before starting and wait again after submitting the measured region. The first wait keeps an earlier operation out of the interval. The second ensures the work you care about has finished. A synchronization point can alter overlap, so place it at the boundary of the workload whose performance you want to report.

## Reconstruct an asynchronous timeline

Assume the device can process one job at a time. A previous job occupies it through 4 ms. At host time zero the program submits two new jobs of 3 ms each. Submission takes 0.2 ms per job and can overlap the previous work.

| Event | Time in ms | What has completed |
| --- | --- | --- |
| Host starts measuring | 0 | Previous work still running |
| Host finishes submissions | 0.4 | New work queued |
| Previous job ends | 4 | Device can begin job one |
| First new job ends | 7 | One result ready |
| Second new job ends | 10 | Both results ready |

Stopping at submission gives 0.4 ms. Waiting at the end without clearing earlier work gives 10 ms. The two new jobs occupy the device for 6 ms. If you first drain the queue, the first new operation starts after its own submission. In this idealized schedule, the timed region then takes about 6.2 ms. The second submission fits behind the first operation.

### Quick check

A synchronized measurement takes 48 ms for 16 completed products. What is the average time in milliseconds per product over that block?

> The timer covers all 16 products together. Divide the elapsed time by the completed count.

**3** milliseconds. This amortized time need not equal the latency of a single isolated call because the block can overlap submission with execution.

## Locate each boundary in the timing loop

The lab allocates the matrix on the selected device once. Five unmeasured products exercise initialization paths. The first `sync()` inside the measurement loop finishes any remaining warm-up work. The CUDA and MPS branches use their respective synchronization functions. On the CPU this helper returns immediately.

Each of seven samples covers twenty products on the same input matrix, for 140 measured products. The final synchronization occurs before the second clock read. Multiplying the elapsed seconds by 1,000 and dividing by 20 gives milliseconds per product. The median summarizes seven block averages. The reported minimum and maximum reveal some variation, but seven averages are insufficient for estimating a request-level tail percentile.

The input never leaves the selected device in the measured region. If your service fetches its inputs over a network or converts results to Python objects, time that longer path separately. Report the matrix size, dtype, hardware, software versions and warm-up policy with each result.

## Compare two ways of averaging rates

A benchmark submits differently sized batches. A quick report averages their throughputs and gives a different answer from counting all completed examples. Use recorded durations here so the calculation is reproducible on any CPU.

```python
from statistics import mean
from math import isclose

batches = [8, 64]
durations_ms = [4, 16]
rates = [1000 * n / t for n, t in zip(batches, durations_ms)]
overall = 1000 * sum(batches) / sum(durations_ms)
per_item_ms = sum(durations_ms) / sum(batches)
print(mean(rates), overall, per_item_ms)
assert mean(rates) == 3000 and overall == 3600
assert isclose(per_item_ms * overall, 1000)
```

The two rates are 2,000 and 4,000 examples per second. The long block dominates elapsed time. Across the full 20 ms the system actually finishes 72 examples, giving 3,600 per second. The reciprocal gives about 0.278 ms per example in aggregate. An individual example in the large batch can still wait for the whole batch to finish.

## Find the cause of a suspicious speedup

A revised training loop removes `loss.item()` from each iteration and reports a 40 percent reduction in host loop time. Loss values are copied only at epoch end. How would you decide whether useful computation became faster or the wait moved?

> Include the final consumption of the results and make the beginning and end conditions identical.

### Worked solution

Warm both versions, feed the same batches and start with an empty device queue. Time through the last required metric copy and completed optimizer update. Compare examples per second and verify the same parameters or losses within tolerance. If the reduction disappears, the old timer was measuring a displaced wait. If completed throughput improves, removing frequent synchronization may have allowed useful overlap. A host and device timeline can distinguish idle gaps from shorter kernels.
