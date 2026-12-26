"""Route inference through Core ML

On Apple silicon, convert a fixed-shape PyTorch inference graph into a Core ML model. The CPU_AND_NE policy permits CPU and Neural Engine execution. The runtime decides placement by operation, shape and hardware. Successful conversion never proves a particular unit executed the graph.

This optional Mac lab compares the converted prediction with a PyTorch reference. Use the Core ML instrument in Instruments or an Xcode performance report to investigate placement on a target device. Compare a warmed CPU_ONLY run under the same input and thermal conditions.

What shape should the Core ML prediction have? If it agrees with PyTorch, does that identify which processor executed each layer?

One row of 16 features passes through 32 hidden units and a four-output layer, giving shape [1, 4]. The comparison checks the numbers. CPU_AND_NE permits two kinds of compute unit, and placement needs an independent device trace.

Switch to CPU_ONLY. Compare numerical error and repeated timings. What evidence would support a claim of Neural Engine use?

Record a device trace showing execution on that unit, along with hardware, OS and model versions. Wall time and a compute policy alone cannot establish placement.

Which component selects eligible operations for the Neural Engine?|Core ML runtime|torch.device("mps")|A PyTorch DataLoader

The selected compute units constrain Core ML scheduling. Unsupported operations may still use CPU.

Apple · Convert a PyTorch model to Core ML|https://apple.github.io/coremltools/docs-guides/source/convert-pytorch-workflow.html
"""

import platform

import torch

if platform.system() != "Darwin" or platform.machine() != "arm64":
    raise SystemExit("Optional lab requires an Apple silicon Mac and coremltools")
import coremltools as ct

torch.manual_seed(2)
x = torch.randn(1, 16)
net = torch.nn.Sequential(
    torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 4)
).eval()
program = torch.export.export(net, (x,)).run_decompositions()
converted = ct.convert(
    program,
    inputs=[ct.TensorType(name="features", shape=x.shape)],
    convert_to="mlprogram",
    compute_units=ct.ComputeUnit.CPU_AND_NE,
)
pred = next(iter(converted.predict({"features": x.numpy()}).values()))
print(pred)
torch.testing.assert_close(torch.tensor(pred).float(), net(x), atol=0.005, rtol=0.005)
