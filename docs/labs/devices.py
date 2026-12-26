"""Select CPU, CUDA or MPS

A tensor has a device in addition to a shape and dtype. GPU kernels generally require the inputs and model parameters on the same device. Move the module before creating its optimizer and inspect the output device.

CUDA builds target supported NVIDIA GPUs. PyTorch also exposes ROCm devices through the cuda interface. On a supported Mac, the MPS backend targets the GPU through Metal. An unavailable accelerator should leave a usable CPU path. Small batches often favor CPU because transfers and launch overhead dominate.

Will changing the device alter the number of output features? Predict the output shape from the input batch and layer definition.

A batch of 16 rows with four features goes through a layer with two outputs. The result has shape [16, 2] on CPU, CUDA or MPS. The example moves the result back to CPU before comparing values within a tolerance.

Force the device to cpu. Compare against the automatic choice on identical weights and inputs. Why use approximate equality?

Parallel reductions, precision settings and kernel implementations can change rounding. Use tolerances justified by the application and report maximum absolute differences.

Which processor does PyTorch MPS target?|Apple-compatible GPU|Apple Neural Engine|A remote CPU

Metal Performance Shaders is a GPU path. Core ML provides a separate route to eligible Neural Engine inference.

PyTorch · GPU acceleration with Metal|https://docs.pytorch.org/docs/stable/notes/mps.html
"""

import os

import torch

torch.manual_seed(3)
auto = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
device = torch.device(os.getenv("ATLAS_DEVICE", auto))
x = torch.randn(16, 4)
model = torch.nn.Linear(4, 2).eval()
with torch.inference_mode():
    reference = model(x)
    out = model.to(device)(x.to(device))
    print(torch.__version__, out.device, out.shape)
    torch.testing.assert_close(out.cpu(), reference, atol=1e-3, rtol=1e-3)
