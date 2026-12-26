"""Measure update size by layer

Implement relative_step(before, after) on two matching dictionaries of floating CPU tensors. Return a dictionary mapping each parameter name to the Python float ratio of the L2 norm of the change to the L2 norm of the original weights. For zero original norm, return 0.0 if unchanged and positive infinity otherwise. Reject mismatched parameter names or shapes with ValueError. Leave inputs and accumulated gradients alone.

A matrix needs the Euclidean norm of all entries together. Compare the norm of the difference with what you would get by subtracting the two norms.

A pure rotation of a vector leaves its length unchanged even though the parameters moved. Taking the vector norm after subtraction catches this. Zero-initialized biases need an explicit policy because division by their initial norm is undefined.
"""

import math

import torch


def relative_step(before, after):
    if before.keys() != after.keys():
        raise ValueError("Parameter names differ")
    ratios = {}
    with torch.no_grad():
        for key, x in before.items():
            if after[key].shape != x.shape:
                raise ValueError("Parameter shapes differ")
            base = torch.linalg.vector_norm(x).item()
            delta = torch.linalg.vector_norm(after[key] - x).item()
            ratios[key] = delta / base if base else (math.inf if delta else 0.0)
    return ratios


def check(fn):
    w = torch.tensor([[3.0, 0.0], [4.0, 0.0]], requires_grad=True)
    start = {"W": w, "b": torch.zeros(2), "c": torch.zeros(1)}
    end = {"c": torch.zeros(1), "b": torch.ones(2), "W": -w}
    out = fn(start, end)
    assert out == {"W": 2.0, "b": math.inf, "c": 0.0}, (
        "Opposite vectors of equal length still moved."
    )
    assert all(isinstance(r, float) for r in out.values())
    assert w.grad is None and w[0, 0].item() == 3
    for bad in ({"b": w}, {"a": torch.zeros(2)}):
        try:
            fn({"a": w}, bad)
        except ValueError:
            continue
        raise AssertionError(
            "Reject mismatched keys and shapes, even if broadcasting would work."
        )


if __name__ == "__main__":
    check(relative_step)
    print("Reference checks passed for relative_step.")
