# Defend a deployment decision

A routing model sends a parcel to manual review when its score reaches zero. An engineer proposes storing the weights at lower precision. Can the smaller representation preserve the existing decisions when the sensor readings drift?

## Define an acceptance rule

Start with a tolerance. At most one percent of decisions may change in any validation scenario. With 1,024 requests per scenario that permits ten changed decisions. Eleven already exceed the limit. This compares a candidate with the reference classifier. Both models can agree and still make a mistake against a ground-truth label.

The script trains a linear classifier on 2,048 synthetic examples. It uses four features, a bias and binary cross-entropy. Keep the same bias and round the four weights onto a symmetric grid. For eight bits the integer range is −127 through 127. For four bits it is −7 through 7. The largest absolute weight sets the scale in each case.

For a single weight of 0.4 with a scale of 0.3, the nearest integer is one and the decoded weight is 0.3. A feature of two therefore changes the score by −0.2. If the original score was 0.1, the new score becomes −0.1 and the routing decision flips.

## Rehearse a release

Compare the reference and the decoded weights on the same 1,024 input rows. Evaluate a base scenario, a constant offset in the first feature, doubled gain on the second and a joint drift in the third and fourth. The same input IDs appear in each scenario.

For the third method, send any four-bit score within 0.15 of zero to the full-precision model. Count both changed decisions and reference calls. The code also calculates a per-request bound on the score error. The simulation stores integer codes in an eight-bit tensor and decodes them for floating-point arithmetic. It measures decision changes without estimating the performance of a packed inference kernel.

```python
import torch
from torch import nn
from torch.nn import functional as F


def fit():
    rng = torch.Generator().manual_seed(81)
    x = torch.randn(2048, 4, generator=rng, dtype=torch.float64)
    truth = x @ x.new_tensor([2.4, -0.65, 0.34, 0.09]) + 0.5
    noise = torch.randn(len(x), generator=rng, dtype=x.dtype)
    y = (truth + 0.35 * noise > 0).double()
    model = nn.Linear(4, 1, dtype=x.dtype)
    opt = torch.optim.Adam(model.parameters(), lr=0.08)
    for _ in range(120):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(model(x).flatten(), y).backward()
        opt.step()
    return model.weight.detach().flatten(), model.bias.detach().item()


def decode_weights(weight, bits):
    limit = 2 ** (bits - 1) - 1
    scale = weight.abs().max() / limit
    integers = (weight / scale).round().clamp(-limit, limit).to(torch.int8)
    return integers * scale


def score(x, weight, bias):
    if x.ndim != 2 or x.size(1) != 4 or not x.isfinite().all():
        raise ValueError("Expected four finite features per row")
    return x @ weight + bias


def study():
    torch.set_num_threads(1)
    torch.manual_seed(53)
    w, bias = fit()
    w8, w4 = decode_weights(w, 8), decode_weights(w, 4)
    plain = torch.randn(
        1024, 4, dtype=w.dtype, generator=torch.Generator().manual_seed(82)
    )
    settings = [
        ("Reference", plain),
        ("Offset", plain + w.new_tensor([0.4, 0, 0, 0])),
        ("Gain", plain * w.new_tensor([1, 2, 1, 1])),
        ("Drift", plain + w.new_tensor([0, 0, 1, 2])),
    ]
    rows = []
    for name, x in settings:
        full = score(x, w, bias)
        low, tiny = score(x, w8, bias), score(x, w4, bias)
        guard = tiny.abs() <= 0.15
        reviewed = torch.where(guard, full, tiny)
        counts = [
            ((logit >= 0) != (full >= 0)).sum().item()
            for logit in (low, tiny, reviewed)
        ]
        rows.append([name, *counts])
        possible = tiny.abs() <= x.abs() @ (w - w4).abs()
        assert not (((tiny >= 0) != (full >= 0)) & ~possible).any()
        print(
            name,
            "reference reviews",
            guard.sum().item(),
            "certified reviews",
            possible.sum().item(),
        )
    for bad in [plain[:, :3], plain * float("nan")]:
        try:
            score(bad, w, bias)
        except ValueError:
            continue
        raise AssertionError("Invalid input accepted")
    # No more than one percent may change in any scenario.
    answer = max(row[2] for row in rows) - len(plain) // 100
    return rows, answer
```

Decisions changed out of 1,024 · At most ten allowed per row

| Scenario | 8-bit | 4-bit | 4-bit + review |

## Look beyond the average

Eight-bit weights change at most one decision per scenario. Four-bit weights change twenty decisions under drift. Sending low-margin cases for review brings that count down to twelve. This misses the limit even though the same rule passes the other three scenarios. A single average across all four would hide the failure.

The margin can be made more informative. For a feature vector `x` and weight error `δ`, the absolute score error is bounded by `sum(abs(x) × abs(δ))`. If a rounded score is farther from zero than this bound, rounding alone cannot flip its sign. Compare this rule with the fixed threshold. The more conservative rule can send many more requests to the reference model.

Inspect the extra counts printed by the program. Under drift the fixed rule reviews 20 requests and the bound flags 62. Estimate the cost of those additional calls before recommending a policy. A rare group may need a separate budget.

## Determine the minimum repair

Under drift, how many of the unguarded four-bit decisions would have to be corrected at minimum to meet the one-percent limit? Assume every correction restores a reference decision without introducing new errors.

> Count the allowed changes in 1,024 requests, then compare with the drift row.

**10** decisions. The limit is ten and the unguarded model changes twenty. The fixed guard corrects eight of those twenty, leaving twelve. It therefore needs at least two more successful corrections in that scenario.

## Specify the service contract

Name the four features and define their units and allowed ranges. Write the order into a schema and convert a dictionary to a feature vector by name. Verify that changing the insertion order has no effect.

Test missing, extra and nonfinite fields. Include one plausible input with the wrong units. Define what the service returns when validation fails and which counts the operator records.

## Choose the evaluation slices

Choose a validation generator and a separate final seed before fitting. Reserve the final data for a single release decision. Define acceptable clean accuracy, maximum disagreement and minimum coverage for each slice.

Take a sample near the decision boundary and one far from it. Explain why the two groups could have different rates of disagreement despite sharing the same weight error.

## Verify the reference and candidate

Save a reference model with its feature schema. Reload it, then compare predictions on a small set of known inputs. Repeat after rounding weights and storing the scale and bias.

Count the actual bytes of each saved artifact and separate payload size from metadata. Check whether a four-bit code occupies half a byte in your representation or a full byte.

## Tune the review rule

Compare fixed thresholds with a per-example bound. Record the number of extra reference calls, changed decisions and accuracy against labeled examples for each validation slice.

Resample request IDs in pairs to estimate the uncertainty of a difference. Keep the reference and candidate responses together. Report the worst slice and justify the review threshold you choose.

## Measure the serving path

Time preprocessing, model execution and response assembly separately. Record cold-start time and warm p50 and p95 latency for the same request sequence. Synchronize any asynchronous accelerator before reading the timer.

Inject a missing field and an out-of-range input. Check that the system handles each one according to its contract. Record the first place a request can be rejected.

## Write the release decision

Freeze the candidate, threshold and fallback, then score the final split once. Describe the actual precision used for computation, the measured memory and latency, and any scenario that fails the acceptance rule.

Give a reviewer the saved artifact, feature contract and test command. Include a rollback condition and the previous artifact identifier. State the evidence that would justify approving another version.
