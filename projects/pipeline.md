# Build a reliable input pipeline

Two readers finish an epoch and the training log shows twice as many events as expected. Has the model seen more evidence, or has it counted the same telemetry twice?

## Identify an observation before counting it

A device logs one reading per time step. Its events have IDs such as `B007`. The letter identifies the device and the zero-padded suffix is the time step. A retry sends the same event again. Treat that retry as one observation and keep a conflicting retry for inspection rather than silently choosing a value.

The example gives devices A, B, C and D 9, 14, 7 and 10 time steps respectively. Every fifth measurement starting at step zero is missing. Each device resends its last row. The input therefore contains 44 rows. Dropping the four exact retries leaves 40 distinct IDs. Removing nine missing readings leaves 31 usable observations, eight from D.

Keep D out of the training stream. A model evaluated on D has to work on a device it has never seen. A random row split could put adjacent readings from the same device on both sides of the boundary. Fit any later imputation or normalization on the training devices alone.

## Inspect the reader with an ID manifest

Write the small CSV into a temporary folder. Load it with pandas, enforce a string type for `event_id` and store one Parquet file per device. The training manifest contains only A, B and C. Reading one field from those files lets us audit coverage before decoding larger feature arrays.

Run the same iterable three ways. A loader with zero worker processes reads the files in the main process. An unsharded loader starts two workers, each with the entire manifest. The sharded loader gives each worker a different slice of the file list. Compare the full multiset of emitted IDs with the expected one. A set alone would hide retries.

```python
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from torch.utils.data import DataLoader, IterableDataset, get_worker_info


class Events(IterableDataset):
    def __init__(self, paths, shard):
        self.paths = paths
        self.shard = shard

    def __iter__(self):
        info = get_worker_info()
        paths = self.paths
        if self.shard and info is not None:
            paths = paths[info.id :: info.num_workers]
        for path in paths:
            frame = pd.read_parquet(path, columns=["event_id"])
            yield from frame.event_id.tolist()


def make_manifest(folder):
    rows = []
    for device, count in zip("ABCD", (9, 14, 7, 10)):
        for t in range(count):
            reading = None if t % 5 == 0 else 10 + t
            rows.append((device, f"{device}{t:03}", reading))
        rows.append(rows[-1])  # An exact retry of the last event.
    csv = folder / "events.csv"
    pd.DataFrame(rows, columns=["device", "event_id", "value"]).to_csv(csv, index=False)
    raw = pd.read_csv(csv, dtype={"event_id": "string"})
    valid = raw.drop_duplicates().dropna(subset=["value"])
    assert valid.event_id.is_unique
    paths = {}
    for name, group in valid.groupby("device"):
        paths[name] = folder / f"{name}.parquet"
        group.to_parquet(paths[name], index=False)
    train = valid[valid.device != "D"]
    return [paths[k] for k in "ABC"], train.event_id.tolist()


def study():
    with TemporaryDirectory() as work:
        paths, expected = make_manifest(Path(work))
        single = list(DataLoader(Events(paths, True), batch_size=None, num_workers=0))
        doubled = list(DataLoader(Events(paths, False), batch_size=None, num_workers=2))
        sharded = list(DataLoader(Events(paths, True), batch_size=None, num_workers=2))
    reference = Counter(expected)
    assert Counter(single) == Counter(sharded) == reference
    assert Counter(doubled) == reference + reference
    assert all(item[0] != "D" for item in sharded)
    columns = [single, doubled, sharded]
    rows = [[d, *[sum(e.startswith(d) for e in col) for col in columns]] for d in "ABC"]
    rows.append(["All", *map(len, columns)])
    answer = len(doubled) - len(set(doubled))
    return rows, answer
```

Events emitted per epoch · Match the manifest

| Device | One reader | Unsharded | Sharded |

## Find the source of the extra rows

The sharded pipeline emits 23 events. Worker zero owns A and C and reads twelve rows. Worker one owns B and reads eleven. The unsharded run reads 46 rows, yet the same 23 IDs appear. Arrival order may differ between workers, so the checks compare counts for each ID instead of comparing the lists directly.

Suppose a model updates after every eight events. Two complete passes through the same observations can increase the number of updates even when they add no information. If you time only the number of rows read, the duplicated stream can look fast. Time the delivery of distinct valid IDs and report duplicates alongside throughput.

This example removes exact retries before splitting. The recorded data also has no conflicting values for a given ID. Add a second reading for `A002` with a different value and inspect which assertion stops the pipeline. Decide whether the conflict calls for a correction record, a quarantine queue or a revised definition of identity.

## Count the unnecessary reads

How many of the events emitted by the unsharded loader are extra copies? Count each unnecessary occurrence once.

> Compare the total number of events with the number of distinct valid IDs in the training manifest.

**23** copies. The unsharded run emits 46 events for 23 distinct IDs. Both workers read every training file. Assigning files by worker index removes those extra reads while preserving all 23 observations.

## Define the record contract

Write the schema for device, event ID and sensor value. Create three small fixtures containing an exact retry, a conflicting retry and an absent reading. Record the expected outcome for every row and show the original and cleaned counts.

Add an event with a leading zero in the device identifier. Verify that the same ID survives both the CSV import and the Parquet round trip.

## Freeze a split by device

Generate more devices with uneven event counts. Choose a validation group before looking at the measurements and leave D for the final test. Write a test for overlapping devices and another for overlapping event IDs.

Fit a fill value on training rows only. Change the validation readings by a large constant and verify that the fill value stays fixed. Record the number of missing measurements in each split.

## Audit one full epoch

Compare the expected and observed ID counters after a single read. Inject one duplicate and one omission so the total count stays constant. Report the exact IDs that expose the error.

Repeat with two workers, then with more workers than files. Check that the union still covers the manifest, and record how many workers get no files.

## Measure useful throughput

Build a larger manifest with several unevenly sized files and a second feature column. Measure the time to the first batch and the time to finish the epoch separately. Report distinct valid IDs per second and the peak memory of the complete job.

Repeat with an unchanged manifest and warm caches. Include the batch size, worker count, file sizes, number of repeats and a summary of the observed variation.

## Interrupt an epoch

Stop a run after a known event and save enough state to continue. A file offset alone may be ambiguous when workers have already prefetched batches. Begin with one reader, then try two.

Compare the combined ID counter from the interrupted and resumed runs with the uninterrupted reference. Report the first duplicate or missing event and explain which state was lost.

## Reproduce the pipeline on a fresh machine

Give a partner the generator, manifest, audit and timing commands. Ask them to reproduce the ID counts before comparing speed. Evaluate your frozen preprocessing on device D and report any features that fall outside the training range.

Submit a file ownership diagram, an ID coverage report and a performance table. Explain which change helped useful throughput most and under what workload you would reverse it.
