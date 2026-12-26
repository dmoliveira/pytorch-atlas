# What would prove that a Neural Engine ran your model?

A converted classifier returns nearly the same four scores as its PyTorch reference. The engineer has evidence that conversion preserved the tested calculation. The product team has two additional questions. How fast will prediction be on a particular device? Which processors execute the operations? Each question requires a different measurement.

Core ML accepts a model representation and a policy specifying which compute units may participate. A policy allowing the CPU and Neural Engine gives the runtime placement choices. Some operations may execute on different units within a single prediction. Eligibility, planned placement and measured execution are distinct pieces of evidence. Keep the model, machine, operating system and input shapes fixed when making a comparison.

The optional main program requires a compatible Apple silicon Mac and Core ML Tools. You can still work through the shape calculation and run the portable experiment below on a CPU. The portable experiment checks agreement criteria that you can reuse during a real conversion.

## Build an evidence table before benchmarking

Suppose an illustrative timing study compares two policies for the same exported model. Times below are invented for arithmetic practice. Load cost is paid once per process and prediction cost is the steady per-request value in this simplified model.

| Policy | Initial load | Each prediction | Total for 10 |
| --- | --- | --- | --- |
| CPU only | 20 ms | 3 ms | 50 ms |
| CPU and Neural Engine permitted | 80 ms | 1 ms | 90 ms |

The second policy saves two milliseconds per prediction and costs sixty extra milliseconds to load. Set `20 + 3n = 80 + n`. The break-even count is 30. A service that keeps the model alive for thousands of requests values steady performance. A short command that launches a process for one request can show the reverse preference.

Even a consistent timing difference cannot identify the processor used for each layer. Inspect the model’s performance report in Xcode and collect a trace on the target hardware. Record what the tool actually reports, distinguishing supported devices or planned assignments from activity observed during prediction.

### Quick check

With the illustrative times above, how many milliseconds does the second policy save over the full lifetime of 100 predictions in one process?

> Add load cost once to each total before subtracting. Use CPU-only time minus the alternative time.

**140** milliseconds. The totals are 320 ms and 180 ms. Ignoring model load would overstate the saving by 60 ms.

## Follow the exported graph to its output

The lab uses a batch containing one row of sixteen features. A linear layer maps to 32 coordinates, ReLU clips negative activations and the last layer returns four scores. Evaluation mode fixes the intended inference behavior. `torch.export.export` captures the tensor calculation for the example input contract, and the decomposition step rewrites operations before conversion.

The converter receives a named input, `features`, and a fixed shape. The program requests an ML Program representation with `CPU_AND_NE`. The prediction call supplies a NumPy array under the same name. Since the model has one output, the example takes the first returned value. With multiple outputs, validate names and shapes individually.

The last check converts scores to float32 and applies absolute and relative tolerances. Repeat it on representative and extreme valid inputs, including observations near a class boundary. Exclude export and model loading from steady-state prediction timings, then report their costs separately.

## Turn output parity into a decision test

Use two simulated outputs to test the acceptance procedure without Core ML. Their values are close enough for a chosen numerical tolerance. Predict whether both labels still match.

```python
import torch

reference = torch.tensor([[.30, .301], [.9, .1]])
candidate = torch.tensor([[.302, .299], [.899, .101]])
torch.testing.assert_close(candidate, reference, atol=.005, rtol=0)
delta = (candidate - reference).abs().amax(1)
flipped = candidate.argmax(1) != reference.argmax(1)
print(delta.tolist(), flipped.tolist())
assert flipped.tolist() == [True, False]
assert torch.isfinite(candidate).all()
```

The first example changes its winning class. The second preserves it. These numbers illustrate a test design and contain no measurements of Apple hardware. In an actual deployment record the input distribution, maximum and percentile errors, decision disagreements and task metrics. Review the mismatches before setting a final tolerance.

## Design a defensible device comparison

You are given a speedup chart labeled “Neural Engine, 3×” with no source trace. Specify a minimal repeatable comparison and explain how you would describe a timing result if placement evidence were unavailable.

> Vary one policy at a time. Decide which measurements correspond to load, prediction and the complete application request.

### Worked solution

Use the same converted artifact, target device, OS version, input sequence and preprocessing. Compare CPU-only and CPU-plus-Neural-Engine eligibility. Warm each path, alternate measurement blocks, record completed prediction distributions and check thermal conditions. Compare task outputs against the same reference. Save the device performance report and an execution trace if available. Without placement evidence, attribute the observed difference to the tested compute-unit policies on that configuration. Leave any claim about which processor executed a specific layer open.
