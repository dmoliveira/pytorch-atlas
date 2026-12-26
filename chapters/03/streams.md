# How do several readers share an endless source?

A server receives an ordered stream of measurement events. You would like two workers to parse them while a model processes the previous batch. Opening the same file independently in both workers can make the job appear twice as busy. Count distinct event IDs and you may find each measurement was consumed twice.

A map-style dataset lets a sampler choose indices and ask for specific items. An iterable dataset provides a procedure that yields the next item. When loader workers hold replicas of that procedure, each needs a rule for deciding which records it owns. Coordination becomes part of the dataset design.

One such rule uses integer remainders. Number the records from zero. Give record `i` to worker `i % W`, where `W` is the number of workers. Worker `k` can generate its owned indices as `k, k + W, k + 2W, …`. Every nonnegative integer has exactly one remainder for a positive divisor. That simple fact proves coverage and disjointness for a fixed, consistently ordered source.

## Audit the last partial round

Send ten records, IDs 0 through 9, to three workers. Draw each worker’s sequence and count its items before considering arrival order.

| Worker | First index | Step | Owned IDs | Count |
| --- | --- | --- | --- | --- |
| 0 | 0 | 3 | 0, 3, 6, 9 | 4 |
| 1 | 1 | 3 | 1, 4, 7 | 3 |
| 2 | 2 | 3 | 2, 5, 8 | 3 |

There are three full rounds and one leftover record. Worker zero receives that remainder. The total is ten and the intersections are empty. Checking only the total would miss the case where ID 6 was read twice and ID 7 disappeared. For a small test, compare the sorted output including repeats to the full reference list.

The rule also has a cost. If workers must each scan and discard most of a compressed file, the I/O can multiply. When many independently readable files exist, assign files or row groups first and decode only the assigned pieces. Balance groups by expected bytes or work if their sizes vary substantially.

### Quick check

Using the same rule with 17 records numbered 0 through 16 and four workers, how many records does worker 2 own?

> Start at index 2 and repeatedly add four while the index remains below 17.

**4**. Worker 2 owns 2, 6, 10 and 14. The single extra record goes to worker zero.

## Follow the worker metadata through the lab

`Records.__iter__` looks up `get_worker_info()` inside iteration, where it can see the worker currently requesting data. A loader with zero worker processes runs in the calling process, so the fallback uses a start of zero and a step of one. With two workers the starts become zero and one, both with step two.

`range(start, 11, step)` excludes 11. The even worker therefore owns six records and the odd worker five. `batch_size=None` leaves the individual records visible. The main guard separates construction of the loader from the class definition so a newly spawned interpreter can import the definition without launching another loader. Sorting before the assertion keeps the coverage test independent of completion order.

## Reproduce an invisible duplicate

Suppose two workers are assigned complementary positions but shuffle their source independently first. A four-record simulation is enough to expose the error without starting any subprocesses.

```python
from collections import Counter

left = [0, 1, 2, 3]
right = [1, 0, 3, 2]
broken = left[::2] + right[1::2]
fixed = left[::2] + left[1::2]
print(Counter(broken), Counter(fixed))
assert len(broken) == len(fixed) == 4
assert Counter(broken) == {0: 2, 2: 2}
assert sorted(fixed) == left
```

The two workers choose different positions and still return identical IDs, 0 and 2. A shared order before partitioning repairs the problem. Another option is to partition by stable ownership first and shuffle only within each private partition. The latter preserves ownership while allowing workers to use independent random seeds.

## Recover after a worker crashes

An importer stores only a global count of processed rows. After ten outputs it crashes. Workers finish at different speeds, and a restart uses a different number of workers. Can skipping the first ten source rows guarantee that every event is committed once? Design a stronger recovery protocol.

> Think about a slow event with a low ID that had begun processing when the crash occurred.

### Worked solution

Ten completed outputs could include ID 10 while ID 3 is still pending. Skipping the first ten would lose ID 3 and might repeat ID 10. Track durable offsets by stable source partition and advance each through a contiguous committed prefix. Make the sink idempotent by keying writes on a unique event ID, or atomically commit the output and offset when the system supports it. On restart, reassign partitions and replay unconfirmed work. Test a crash between an output write and the checkpoint.
