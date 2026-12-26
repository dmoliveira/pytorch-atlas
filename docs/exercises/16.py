"""Exercise 16 · Measure update size by layer

Implement relative_step(before, after) on two matching dictionaries of floating CPU tensors. Return a dictionary mapping each parameter name to the Python float ratio of the L2 norm of the change to the L2 norm of the original weights. For zero original norm, return 0.0 if unchanged and positive infinity otherwise. Reject mismatched parameter names or shapes with ValueError. Leave inputs and accumulated gradients alone.

Hint — A matrix needs the Euclidean norm of all entries together. Compare the norm of the difference with what you would get by subtracting the two norms.
"""

import math

import torch


class PendingExercise(Exception):
    pass


def relative_step(before, after):
    raise PendingExercise  # Replace this line with your implementation.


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
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(relative_step)
    except PendingExercise:
        print("Pending. Implement relative_step and run again.")
    else:
        print("Checks passed for relative_step. Add one test of your own.")
