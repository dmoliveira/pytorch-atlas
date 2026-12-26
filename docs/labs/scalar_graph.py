"""A backward engine in plain Python

One sensor reading enters a circuit three times. Its output is x² + x. If x moves by a tiny amount, how much will the output move? Give each operation a list of incoming edges. Store the local derivative on each edge as you build the circuit.

Walk from the output to its parents to find all the nodes, then reverse their finishing order. Each node has received all downstream contributions by the time it passes them on. The graph visits x once but the product has two distinct edges to x. This small reverse-mode engine uses neither a tensor library nor symbolic algebra.

At x = 3, write the three contributions to the input gradient before running the program.

Both incoming product edges contribute 3 and the direct addition contributes 1. The sum is 7. As a check, the slope of x² + x is 2x + 1.

Try x = −0.25 first with y = x * x + x, then with y = (x * x + x).relu(). What happens to all three paths? Predict and update the assertion for the second run.

Before ReLU, the slope is 2 × (−0.25) + 1 = 0.5. The preactivation is −0.1875. ReLU transmits zero through its incoming edge, so each earlier contribution is zero. Check that x.grad == 0. At exactly zero our chosen subgradient is also zero.

What goes wrong if each parent gradient is assigned instead of incremented?|The last incoming edge overwrites the other paths|The forward value becomes negative|The traversal visits infinitely many nodes

The derivative of a reused input is a sum. The two product edges contribute x each and the direct addition contributes one.

Andrej Karpathy · micrograd|https://github.com/karpathy/micrograd
"""


class Scalar:
    def __init__(self, value, edges=()):
        self.value, self.edges, self.grad = value, edges, 0.0

    def __add__(self, other):
        return Scalar(self.value + other.value, [(self, 1), (other, 1)])

    def __mul__(self, other):
        return Scalar(
            self.value * other.value, [(self, other.value), (other, self.value)]
        )

    def relu(self):
        return Scalar(max(0, self.value), [(self, float(self.value > 0))])

    def backward(self):
        order, seen = [], set()

        def visit(node):
            if node in seen:
                return
            seen.add(node)
            for parent, _ in node.edges:
                visit(parent)
            order.append(node)
            node.grad = 0.0

        visit(self)
        self.grad = 1.0
        for node in reversed(order):
            for parent, slope in node.edges:
                parent.grad += slope * node.grad


x = Scalar(3.0)
y = x * x + x
y.backward()
print("output", y.value, "input derivative", x.grad)
assert x.grad == 2 * x.value + 1
