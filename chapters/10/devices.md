# Which part of the computation actually moved?

A student moves an image classifier to a GPU and gets a device mismatch on the first batch. A second student runs the same program successfully and sees little speedup. These problems have a common starting point. Draw the location of the model, its buffers, each input and any intermediate tensors created manually inside the forward pass.

The CPU executes general-purpose host code and often handles file access, decoding and batch assembly. A GPU can apply many arithmetic operations concurrently. PyTorch exposes CUDA devices for compatible NVIDIA systems and the MPS backend for supported Apple GPU operations. Calling `to("mps")` selects GPU execution through that backend. Apple Neural Engine eligibility is a separate deployment question explored in the Core ML lesson.

A tensor has a device, a numeric dtype and a shape. Changing its device preserves its logical dimensions. Moving it may allocate storage and transfer or reorganize data. Even on hardware with shared physical memory the software must obey placement, synchronization and layout requirements. Treat device placement as part of the program’s data flow.

## Draw a boundary around a training step

A batch contains 32 grayscale images, each 64 by 64, represented as float32. Each image has one int64 label. The classifier produces ten float32 scores per image. Count the bytes crossing a hypothetical host-to-accelerator boundary if you send inputs and labels in and copy all scores out.

| Tensor | Shape | Bytes per value | Total bytes |
| --- | --- | --- | --- |
| Images | 32 × 1 × 64 × 64 | 4 | 524288 |
| Labels | 32 | 8 | 256 |
| Scores | 32 × 10 | 4 | 1280 |

Inputs dominate this example. Returning only one int64 predicted class per image uses 256 bytes. During training you could also accumulate a count of correct examples on the device and return a single total less frequently. These are logical payload sizes. Actual transfer time depends on layout, the hardware path, queueing and synchronization. A tiny scalar read can be expensive when it forces the host to wait for earlier work.

### Quick check

Keep the image resolution, batch size and precision but switch to three color channels. How many bytes does the image tensor alone contain?

> The number of scalar values triples. The size of each value stays at four bytes.

**1572864** bytes. That is 1.5 MiB, where one MiB is 1,048,576 bytes.

## Trace both copies of the input in the lab

The program prefers an available CUDA device, then MPS, then the CPU. The environment variable `ATLAS_DEVICE` lets you override that choice. Availability means the runtime can use that backend. Individual operations, dtypes and model sizes still need testing.

The reference is evaluated before moving the module. `model.to(device)` moves its registered parameters and buffers in place. `x.to(device)` returns the tensor to use for the forward pass, leaving the original variable available. The output remains `[16, 2]` because the layer maps four features to two for each of sixteen examples.

Returning the result to the CPU makes the comparison straightforward. Different arithmetic orders can cause small discrepancies. Define tolerances against a reference and examine whether the differences change a downstream decision. A passing comparison on one random batch is an initial check of the path.

## Keep a constant beside the model

A custom layer stores a calibration offset. Register it as a buffer so it travels with the module and appears in checkpoints without becoming an optimizer parameter. Use a dtype conversion on CPU to make this behavior visible on any machine.

```python
import torch

class Correct(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("offset", torch.tensor([1., 2.]))
        self.plain = torch.tensor([1., 2.])

    def forward(self, x):
        return x - self.offset

layer = Correct().to(dtype=torch.float64)
x = torch.tensor([[4., 6.]], dtype=torch.float64)
print(layer(x).tolist(), list(layer.state_dict()))
assert layer.offset.dtype == x.dtype and layer.plain.dtype == torch.float32
assert list(layer.state_dict()) == ["offset"] and not list(layer.parameters())
```

The output is `[3, 4]`. The registered offset follows the conversion. The ordinary attribute keeps its original dtype. The same distinction matters for device moves. For a temporary tensor needed only inside a call, use a factory such as `x.new_zeros(...)` or `torch.zeros_like(x)` so it inherits the relevant placement.

## Choose a measurement for a deployment decision

An accelerator completes a batch’s arithmetic in 2 ms, input preparation takes 7 ms and device coordination takes 3 ms. A CPU implementation needs the same preparation and 6 ms of arithmetic with no device coordination. Compare sequential request latencies. What would you measure next for sustained throughput?

> Draw the serial stages on one timeline. Then consider which stages can overlap between successive requests.

### Worked solution

The accelerator path takes `7 + 3 + 2 = 12` ms per isolated request and the CPU path takes 13 ms. The arithmetic alone shows a threefold improvement, but the request saves only one millisecond. For sustained work measure completed examples per second over a warmed pipeline with realistic batching and input workers. Record request latency percentiles separately. Preparation may overlap with the previous batch’s device work, while queueing can increase individual latency.
