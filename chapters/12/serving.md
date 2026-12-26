# How can a valid tensor describe the wrong trip?

A prediction service accepts two fields, trip length and number of stops. A mobile client constructs its request in a different order from a desktop client. Both send valid numbers. If the service converts the dictionary values directly into a list, the model can receive a distance in its stops position with no shape error or exception.

An inference contract describes the meaning and representation of the input, the allowed values, the preprocessing procedure and the meaning of the output. It connects a trained model to the program calling it. A weight file alone cannot tell a caller whether distance was measured in meters or kilometers, whether a count can be fractional or which label corresponds to output index zero.

Place checks at the boundary where the request still has meaningful field names. After validation, build tensors in the declared training order. Keep a small collection of raw requests and expected outputs that travel with the model version. These reference cases catch mistakes that a tensor shape test cannot see.

## Price the cost of a swapped feature

A teaching model predicts travel minutes as `3 × distance_km + 2 × stops + 4`. The validated record says eight kilometers and one stop. Compare three encodings that would all fit a two-feature layer.

| Encoding | First feature | Second feature | Prediction |
| --- | --- | --- | --- |
| Training convention | 8 | 1 | 30 |
| Fields reversed | 1 | 8 | 23 |
| Meters supplied as km | 8000 | 1 | 24006 |

The first and second outputs both look plausible, making the swap hard to catch by monitoring only an average. The third is extreme, but a scale check is no substitute for documenting a unit conversion. Use test cases where the two feature values differ and where each field changes independently. Equal inputs such as `[2, 2]` would conceal an ordering bug.

### Quick check

With the teaching model, keep the number of stops fixed and increase the distance by two kilometers. By how many minutes should the prediction increase?

> A difference between two predictions cancels the intercept and every unchanged feature.

**6** minutes. The distance coefficient is three minutes per kilometer. A two-minute-per-kilometer response would suggest that the input reached the wrong coefficient.

## Follow the baseline from names to a scalar

The baseline changes the coefficients to `[2, 3]` and the bias to one. The key-set comparison rejects an unknown or absent feature. Looking up each field in `schema` order places distance first even though the example dictionary lists stops first. For five kilometers and one stop the returned value is `2 × 5 + 3 × 1 + 1 = 14`.

The explicit shape check rejects accidental extra dimensions and `isfinite` catches NaN and infinity. Those checks still admit negative distance and fractional stops. The invalid examples at the end are negative tests. They succeed when the function rejects an invalid request and raise an assertion if the bad record slips through. An inference decorator avoids building a gradient path around this calculation.

## Enforce units and a count type before conversion

Adapt a client that always supplies distance in meters. Use an explicit field name for the unit. Decide how the adapter should treat a Boolean stop count, which Python otherwise accepts as a kind of integer.

```python
import math

def encode(row):
    if set(row) != {"distance_m", "stops"}:
        raise ValueError("Unexpected fields")
    d, n = row["distance_m"], row["stops"]
    if type(d) not in (int, float) or not (0 <= d <= 1_000_000) or not math.isfinite(d):
        raise ValueError("Distance outside service range")
    if type(n) is not int or not 0 <= n <= 500:
        raise ValueError("Invalid stop count")
    return [d / 1000, n]

features = encode({"stops": 2, "distance_m": 3500})
print(features)
assert features == [3.5, 2]
for bad in [True, -1, 1.5]:
    try:
        encode({"distance_m": 3500, "stops": bad})
    except ValueError:
        continue
    raise AssertionError("Accepted invalid stop count")
```

The adapter returns `[3.5, 2]`. The upper limits define an illustrative service region and should come from a real product specification. Rejecting unsupported requests is often easier to diagnose than silently clipping them into plausible-looking predictions. Record validation failures by reason and examine changes after client releases.

## Recover from a preprocessing change

Version two standardizes distance before applying its learned weights. During a rollout some servers use version-one preprocessing with version-two weights. Shape and finiteness checks all pass. Propose a packaging and validation strategy that detects this mismatch before ordinary traffic reaches the server.

> Include a raw request near the mean distance and another far from it. Track the versions of both transformation state and weights.

### Worked solution

Package the schema, ordered features, fitted mean and scale, weights and output units under a single versioned manifest. Load them as one release. At startup, run raw reference records through the real request adapter and compare both prepared tensors and predictions with saved expectations. Reject a release with incompatible component versions or failed reference outputs. Compare a small set of mirrored requests against the previous version during rollout. Keep the complete previous bundle available for rollback.
