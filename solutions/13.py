"""Send gradients down every edge

Implement reverse(parents) for a scalar expression graph with nodes numbered in forward order. parents[i] lists pairs (j, local_slope) for edges from j into i, with j < i. A parent may appear twice. Return one derivative of the final node with respect to each node, in the original order. A source node has no parents. The graph is nonempty.

Seed the output derivative with one. Visit node indices from last to first. What should happen if two paths reach the same source?

Each edge carries its local slope multiplied by its child’s accumulated derivative. Adding these contributions handles reuse. For u = x × x and y = u + x at x = 3, the two product edges each carry 3 and the direct path adds 1. A disconnected node stays at zero. The pass takes time linear in the number of nodes and edges.
"""


def reverse(parents):
    grad = [0.0] * len(parents)
    grad[-1] = 1.0
    for child in reversed(range(len(parents))):
        for parent, slope in parents[child]:
            grad[parent] += grad[child] * slope
    return grad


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
    check(reverse)
    print("Reference checks passed for reverse.")
