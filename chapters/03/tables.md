# Which parts of a spreadsheet belong in a model?

A workshop wants to predict tool wear from temperature and shaft speed. The technician hands you a spreadsheet containing an equipment code, both measurements and an inspection result. Feeding every column to a network would let it see the answer during training. Throwing away the equipment code immediately would make a bad prediction hard to investigate.

Give each field a role before reading the first batch. A key connects observations to their origin. A feature is a value available when the prediction is made. A target is the outcome you want to learn. Fields can look similar on disk and have completely different roles. The characters `007` may identify a machine whose inventory record would be lost if a parser converted the code to integer 7.

CSV represents rows as text, so the reader must decide how to interpret each field. Parquet records a schema and organizes data by column within groups of rows. Reading only selected columns is called projection. Selecting rows with a condition is filtering. Both can reduce memory use, but only a suitable storage layout and reader can skip the corresponding bytes on disk. Measure the full read when performance matters.

## Reconcile the model matrix with its source rows

Suppose a first pipeline requires both measurements. Keep the machine code beside the feature matrix so you can identify which rows survive. A dash here means the instrument supplied no reading.

| Source row | Machine | Temperature °C | Speed rpm | Inspection |
| --- | --- | --- | --- | --- |
| 0 | 007 | 21 | 500 | pass |
| 1 | 010 | — | 640 | fail |
| 2 | 032 | 0 | 800 | pass |

Filtering on the presence of both measurements retains rows 0 and 2. The ordered matrix is `[[21, 500], [0, 800]]` and the audit keys are `["007", "032"]`. Zero is a real temperature. A truth-value filter could remove it accidentally. Apply the very same row selection to the inspection labels before resetting any index.

The discarded row is the only failure. This tiny example shows how an apparently harmless cleanup can remove the outcome you most want to predict. Count missingness by group and class on training data. Consider fitting an imputer and keeping an indicator for readings that were absent.

### Quick check

Use only speed as the feature and keep every row with a recorded speed. How many bytes are needed for the raw values in a float32 feature tensor?

> Count the remaining rows and columns. Each float32 value occupies four bytes.

**12** bytes. There are three rows and one feature. Key strings, the original frame and tensor metadata use additional storage.

## Inspect the boundaries in the Python pipeline

`StringIO` lets the example exercise a real CSV reader without a separate file. The explicit string dtype protects leading zeros. `isna().sum()` reports one missing temperature. Writing with `index=False` keeps the incidental DataFrame index out of the data schema.

The lab reads back a one-column frame using `columns=["rpm"]`. Retaining two dimensions means a linear layer can read the second axis as the input features. The call to `to_numpy` fixes the numeric dtype and requests a copy. `torch.from_numpy` can then share that array’s storage, so future in-place tensor edits can affect the array. Keeping the original keys alongside the projected values is safe here because row order was preserved. Make that alignment explicit when joins or filters enter the pipeline.

## Repair a shuffled label file

Inspection results arrive in a different order. Predict how many incorrect labels a positional pairing would produce. Then verify that joining on a unique key repairs the mismatch.

```python
from io import StringIO
import pandas as pd

sensors = pd.read_csv(StringIO("id,rpm\n007,500\n010,640\n032,800\n"),
                      dtype={"id": "string"})
labels = pd.DataFrame({"id": ["010", "032", "007"], "fail": [1, 0, 0]})
joined = sensors.merge(labels, how="left", on="id", validate="one_to_one")
print(joined[["id", "fail"]].to_dict("records"))
assert joined["fail"].notna().all()
assert joined["fail"].tolist() == [0, 1, 0]
assert (joined["fail"].to_numpy() != labels["fail"].to_numpy()).sum() == 2
```

A positional pairing falsely marks 007 and misses the failure on 010. The merge preserves the sensor-side keys. Validation rejects duplicate keys on either side. A missing match is a separate concern, so the program also checks that the label column is complete.

## Plan a day of multi-file ingestion

A machine can send several readings per shift. You receive one file per hour, some overlapping after a retry. Explain why deduplicating on machine ID alone destroys useful observations. Propose a key, a conflict policy and two totals to publish with every ingest.

> Decide whether two readings from the same machine represent one event or two. Consider a correction that arrives later with a changed value.

### Worked solution

Prefer an immutable event ID supplied by the device. Otherwise combine machine ID, a timestamp with a declared time zone and a sequence number that distinguishes repeated readings. Collapse exact retries while keeping their source locations for an audit. If the same key carries different measurements, use an explicit revision number or quarantine the conflict. Record counts of incoming rows and unique accepted events, with dropped duplicates and conflicts reconciled against the difference. This makes a sudden input loss visible before training.
