"""Stream without duplicates

An iterable dataset yields samples in order and can read more data than fits in memory. Worker processes each receive a replica of the iterable. If each starts at record zero and reads to the end, training sees duplicate observations.

Assign records using an offset and stride. For real object storage, partition file names before opening them to avoid reading discarded bytes. Track counts and identifiers during development. Multiple processes can cost more than they save on tiny inputs.

With two workers reading IDs 0 through 10, which IDs will worker 1 produce? Which worker sees an extra row?

Worker 1 starts at 1 and advances by two, producing 1, 3, 5, 7 and 9. Worker 0 also gets 10, so it reads six rows. The union contains exactly eleven IDs even if arrival order changes.

Run once with zero workers and once with two. Compare sorted IDs and wall time. Why is the main guard useful on macOS?

The guard keeps newly spawned interpreters from recursively starting loaders. Both runs should yield IDs 0 through 10 exactly once.

Worker one of three owns which stream with stride three?|1, 4, 7, 10|1, 2, 3, 4|0, 3, 6, 9

Assign the worker ID as the initial offset and the worker count as the stride.

PyTorch · Iterable datasets and worker replicas|https://docs.pytorch.org/docs/stable/utils/data.html#torch.utils.data.IterableDataset
"""

from torch.utils.data import DataLoader, IterableDataset, get_worker_info


class Records(IterableDataset):
    def __iter__(self):
        info = get_worker_info()
        start, step = (info.id, info.num_workers) if info else (0, 1)
        yield from range(start, 11, step)


if __name__ == "__main__":
    ids = list(DataLoader(Records(), batch_size=None, num_workers=2))
    print(ids)
    assert sorted(ids) == list(range(11))
