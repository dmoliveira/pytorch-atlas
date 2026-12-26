"""Exercise 13 · Send gradients down every edge

Implement reverse(parents) for a scalar expression graph with nodes numbered in forward order. parents[i] lists pairs (j, local_slope) for edges from j into i, with j < i. A parent may appear twice. Return one derivative of the final node with respect to each node, in the original order. A source node has no parents. The graph is nonempty.

Hint — Seed the output derivative with one. Visit node indices from last to first. What should happen if two paths reach the same source?
"""


class PendingExercise(Exception):
    pass


def reverse(parents):
    raise PendingExercise  # Replace this line with your implementation.


def check(fn):
    assert fn([[]]) == [1]
    square = [[], [(0, 3), (0, 3)], [(1, 1), (0, 1)]]
    assert fn(square) == [7, 1, 1], (
        "Multiplication by the same variable produces two edges."
    )
    fork = [[], [], [(0, 2)], [(0, -3)], [(2, 4), (3, 5)]]
    assert fn(fork) == [-7, 0, 4, 5, 1], (
        "Accumulate both branches and ignore disconnected inputs."
    )
    assert fn([[], [(0, 0.1)], [(1, 0)]]) == [0, 0, 1], (
        "A zero local slope blocks the incoming gradient."
    )
    chain = [[]] + [[(i, 1.0)] for i in range(1500)]
    assert fn(chain) == [1] * len(chain), (
        "Use the supplied order instead of recursive traversal."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(reverse)
    except PendingExercise:
        print("Pending. Implement reverse and run again.")
    else:
        print("Checks passed for reverse. Add one test of your own.")
