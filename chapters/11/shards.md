# Which reader owns each file?

A training job uses several processes, each with multiple data-loader workers. A local worker ID starts at zero inside each process. If a worker uses only that number to select files, every process may read the same subset. A rank alone has the opposite problem, leaving workers within a rank competing for identical records.

Start with a common manifest of stable file names. Let `R` be the number of ranks and `W` the number of workers in each rank. Identify a reader by the flattened number `rank × W + worker`. These numbers cover zero through `R × W − 1` exactly once. Assign manifest position `i` to the reader given by its remainder modulo the total number of readers.

This construction assumes equal worker counts and a consistent manifest ordering. If machine configurations differ, assign each rank a starting offset equal to the sum of all previous worker counts. If no loader subprocesses are used, the main process still acts as one reader. Document those conventions before running on a larger cluster.

## Find the bottleneck behind equal file counts

Take two ranks with two workers each. Eight files require an estimated `[12, 2, 2, 2, 10, 2, 2, 2]` seconds to decode. Distribute them by strided manifest position.

| Rank | Worker | Reader | Positions | Decode seconds |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0, 4 | 22 |
| 0 | 1 | 1 | 1, 5 | 4 |
| 1 | 0 | 2 | 2, 6 | 4 |
| 1 | 1 | 3 | 3, 7 | 4 |

Each reader receives two files. The slowest finishes in 22 seconds assuming each reads serially and readers run concurrently without contention. The total work is 34 seconds, so ideal perfect divisibility would suggest 8.5 seconds per reader. The longest indivisible file already needs twelve seconds. That gives a tighter lower bound. Splitting large files into independently readable row groups can help when indivisibility is the main obstacle.

### Quick check

Keep the same file assignments. A dedicated cache reduces file 0 from 12 seconds to 5. What is the new slowest reader time in seconds?

> Only reader zero owns file 0. Its other file still takes ten seconds.

**15** seconds. The remaining readers still finish after four. The slowest reader continues to set the end of this simplified workload.

## Interpret the two nested loops in the lab

The program creates nineteen file names with zero-padded numbers. Rank 1 and worker 0 map to reader `1 × 2 + 0 = 2`. The step is `3 × 2 = 6`. Its assigned positions are therefore 2, 8 and 14. Reader zero gets the extra file at position 18.

The expression `files[reader :: ranks * workers]` divides before reading, which avoids every reader scanning the payload of every file. The final comparison flattens the partitions and sorts the result. Sorting keeps repeated entries visible. A set comparison could miss duplicated reads if every expected file also appeared. For production manifests, validate stable IDs separately if different file names can refer to the same data.

## Schedule large files first

Build a deterministic plan that assigns the next largest file to the reader with the smallest accumulated cost. Predict how far this simple heuristic gets from the twelve-second lower bound.

```python
costs = [12, 2, 2, 2, 10, 2, 2, 2]
plan = [[] for _ in range(4)]
load = [0] * len(plan)
for index in sorted(range(len(costs)), key=costs.__getitem__, reverse=True):
    reader = min(range(len(plan)), key=load.__getitem__)
    plan[reader].append(index)
    load[reader] += costs[index]
print(plan, load)
assert sorted(i for group in plan for i in group) == list(range(8))
assert max(load) == 12 and sum(load) == 34
```

The loads become 12, 10, 6 and 6 seconds. This schedule meets the lower bound for the example. Greedy assignment does not always find the optimum. Real timings can also change with network contention, decompression ratios and cached pages. Keep a deterministic tie-breaking rule so every rank constructs an identical plan.

## Handle an uneven number of training batches

After balancing decode time, rank zero still yields 101 complete training batches while rank one yields 99. The model uses ordinary synchronized gradient reductions. Why can a fast reader still hang the job? Propose a plan that makes the update counts compatible and reports its cost.

> List which processes would enter the hundredth backward pass. File ownership and optimizer-step scheduling are different problems.

### Worked solution

Rank zero can reach a collective in step 100 after rank one has finished and stopped participating. The missing peer can cause a stall or an error. Build a shared step plan from row counts and redistribute records to give each rank 100 complete batches if feasible. Alternatively, stop both at 99 and record the two omitted batches, rotating omissions across epochs. When padding, mark synthetic repeats and handle gradient weighting explicitly. Verify per-rank step counts alongside coverage and load estimates.
