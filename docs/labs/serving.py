"""Test an inference contract

An exported model sits behind a contract specifying feature order, shape, type, allowed values and output meaning. A finite input with two reversed columns can pass a shape check while giving an absurd prediction.

Bundle a schema with the weights and build tensors from named fields in canonical order. Reject missing and extra fields. Log aggregate failure counts and latency without collecting raw user data. Compare a small set of reference predictions after any runtime change.

The input dictionary lists stops first. What value should the service return for one stop and five kilometers?

The schema orders distance before stops, producing [5, 1] regardless of insertion order. The result is 2 × 5 + 3 × 1 + 1 = 14. Accidentally using dictionary iteration order would give 18.

Pass reversed fields, an extra field and NaN. Identify which requests should succeed. Add a physical range check for distance.

Reordering named fields is safe because the schema controls construction. Reject extra keys and nonfinite values. For distance, validate a nonnegative number in the documented unit before inference.

Which test detects a silent feature swap?|A known input and expected prediction|A file-size comparison|A count of layer names

A reference case with distinct feature values and weights tests the whole preprocessing path.

PyTorch · Exported program input constraints|https://docs.pytorch.org/tutorials/intermediate/torch_export_tutorial.html
"""

import torch

schema = ("distance_km", "stops")


@torch.inference_mode()
def predict(row):
    if set(row) != set(schema):
        raise ValueError("Wrong features")
    x = torch.tensor([row[k] for k in schema], dtype=torch.float32)
    if x.shape != (2,) or not torch.isfinite(x).all():
        raise ValueError("Expected two finite scalars")
    return (x @ torch.tensor([2.0, 3.0]) + 1).item()


print(predict({"stops": 1, "distance_km": 5}))
assert predict({"stops": 1, "distance_km": 5}) == 14
for bad in ({"stops": 1}, {"stops": 1, "distance_km": float("nan")}):
    try:
        predict(bad)
    except ValueError:
        continue
    raise AssertionError("Bad input accepted")
