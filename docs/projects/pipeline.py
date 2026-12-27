"""Build a reliable input pipeline

Run with Python and the course requirements. Use --reveal after your prediction.
https://dmoliveira.github.io/pytorch-atlas/#project/pipeline
"""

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
        print("Events emitted per epoch · Match the manifest")
        print("Device | One reader | Unsharded | Sharded")
        for row in rows:
            print(row[0], *(round(x, 4) for x in row[1:]), sep=" | ")
        if "--reveal" in sys.argv:
            print("Check", answer)
