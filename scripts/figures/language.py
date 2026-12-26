"""Backpropagation, character models, a tiny decoder and training diagnostics."""

from math import exp, log, sqrt

from . import figure


@figure(
    "Recover a missing gradient path",
    "Input x",
    [i / 2 for i in range(-6, 7)],
    2,
    "Derivative with respect to x",
    ["Direct path", "First product path", "Second product path", "Total"],
    "For a = x² and L = a(a + 1) + a, break the derivative into the direct term and both contributions through the product.",
)
def scalar_graph(x):
    a = x * x
    parts = [2 * x, 2 * x * (a + 1), 2 * x * a]
    return (
        parts + [sum(parts)],
        f"At x = {x:g} the two edges of x × x each carry {x * (2 * a + 2):g}. The forward value {a * (a + 1) + a:g} is unchanged if the sign of x flips.",
    )


@figure(
    "Change the second label",
    "Second target",
    range(-4, 5),
    -2,
    "Shared and local derivatives",
    ["Row 0", "Row 1", "Shared bias", "First weight"],
    "Hold both predictions at zero. The second example has first coordinate two, so its contribution to the weight derivative is twice its contribution to the bias.",
)
def matrix_backward(target):
    a, b = -1, -target
    return (
        [a, b, a + b, a + 2 * b],
        f"The summed contributions give bias derivative {a + b} and weight derivative {a + 2 * b}. A zero bias gradient can coexist with a nonzero weight gradient.",
    )


@figure(
    "Shrink a numerical probe",
    "Step size h",
    [
        1,
        0.5,
        0.25,
        0.1,
        0.01,
        0.001,
        0.0001,
        0.00001,
        0.000001,
        0.0000001,
        0.00000001,
        0.000000001,
        0.0000000001,
    ],
    0.01,
    "Correct digits estimated from absolute error, capped at 16",
    ["Exact arithmetic", "Float64"],
    "Check the derivative of w³ at two. Each extra unit on the scale corresponds to a tenfold reduction in absolute error. Look for the step where floating-point cancellation wins.",
)
def check_gradient(h):
    lo, hi = 2 - h, 2 + h
    estimate = (hi * hi * hi - lo * lo * lo) / (2 * h)

    def digits(error):
        return -log(max(error, 1e-16), 10)

    return (
        [digits(h * h), digits(abs(estimate - 12))],
        f"The centered estimate is {estimate:.11g}. Theory leaves error {h * h:.2g}. Direct floating-point evaluation differs from 12 by {abs(estimate - 12):.2g}.",
    )


@figure(
    "Turn a hidden XOR feature into decisions",
    "Output weight",
    [x / 2 for x in range(-8, 9)],
    0,
    "Predicted probability of class 1",
    ["Equal bits", "Different bits"],
    "Keep the bias at zero. Equal bits give hidden value −1 and different bits give +1. Find the side where the loss prefers a positive weight.",
    kind="curve",
)
def hand_mlp(weight):
    p = 1 / (1 + exp(-weight))
    return (
        [1 - p, p],
        f"Mean log loss is {-log(p):.4f}. Its derivative with respect to the output weight is {p - 1:.4f}, which shrinks as the correct predictions become more confident.",
    )


@figure(
    "Read the next-character distribution",
    "Current symbol",
    [".", "a", "n"],
    ".",
    "Next-symbol probability",
    ["Dot", "a", "n"],
    "Each character selects a different row of the transition table. Start from the boundary symbol and trace the chance of generating a single n.",
)
def bigrams(current):
    counts = {".": [0, 2, 1], "a": [2, 0, 2], "n": [1, 2, 0]}[current]
    total = sum(counts)
    return (
        [n / total for n in counts],
        f"Counts {counts} give a denominator of {total}. The probability of stopping at this step is {counts[0]}/{total}.",
    )


@figure(
    "Give an unseen letter a chance",
    "Added count per letter",
    range(11),
    1,
    "Probability after smoothing",
    ["A", "B", "C"],
    "Start with counts [3, 1, 0]. Watch how the first observed letter pays for the extra probability assigned to the other two.",
    kind="curve",
)
def smoothing(k):
    total = 4 + 3 * k
    probs = [(n + k) / total for n in [3, 1, 0]]
    cost = f"{-log(probs[2]):.3f} nats" if k else "infinite"
    return (
        probs,
        f"Total effective count is {total}. For a held-out C the loss is {cost}.",
    )


@figure(
    "Find the zero of a likelihood gradient",
    "Effective count of C",
    range(1, 11),
    5,
    "Total negative log likelihood gradient",
    ["Logit A", "Logit B", "Logit C"],
    "The model keeps probabilities 0.2, 0.3 and 0.5. Hold counts for A and B at two and three. Change how often the corpus actually contains C.",
)
def table_logits(c):
    total = 5 + c
    gradients = [round(p * total - k, 6) for p, k in zip([0.2, 0.3, 0.5], [2, 3, c])]
    return (
        gradients,
        f"Expected C count is {total / 2:g} against {c} observations. The three derivatives sum to zero because a common logit shift leaves probabilities fixed.",
    )


@figure(
    "Split two histories with a longer context",
    "Occurrences of cat",
    range(3),
    1,
    "Best possible third-character accuracy",
    ["Last letter", "Last two letters"],
    "Keep two copies of bar. Split the other two examples between car and cat. Both histories end in a, so a one-letter model shares one prediction.",
)
def context_mlp(cats):
    one = max(4 - cats, cats)
    two = 2 + max(2 - cats, cats)
    return (
        [one / 4, two / 4],
        f"There are {2 - cats} car, {cats} cat and 2 bar examples. The additional context makes {two - one} more predictions possible out of four.",
    )


@figure(
    "Rebuild banana after every merge",
    "Rules applied",
    range(4),
    1,
    "Bytes per token · unused positions are zero",
    [f"Slot {i + 1}" for i in range(6)],
    "Try the three ordered rules an → X, bX → Y and YX → Z. Follow what happens to sequence length and the number of original bytes.",
)
def byte_pairs(rounds):
    sequence = "banana"
    vocab = {c: c for c in sequence}
    for pair, token in [("an", "X"), ("bX", "Y"), ("YX", "Z")][:rounds]:
        vocab[token] = "".join(vocab[c] for c in pair)
        sequence = sequence.replace(pair, token)
    parts = [vocab[t] for t in sequence]
    assert "".join(parts) == "banana"
    return (
        [len(s) for s in parts] + [0] * (6 - len(parts)),
        f"{' '.join(sequence)} decodes as {' + '.join(parts)}. The {len(sequence)} tokens still cover exactly six bytes.",
    )


@figure(
    "Change one value in the second head",
    "Value at the final token",
    range(11),
    5,
    "Head outputs and projected coordinates",
    ["Head 0", "Head 1", "Sum", "Difference"],
    "Both attention distributions stay fixed. The projection forms the sum and the difference. Which output changes sign?",
)
def split_heads(value):
    h0, h1 = 4, 1 + 0.7 * value
    return (
        [h0, h1, h0 + h1, h0 - h1],
        f"Head 1 contributes 1 + 0.7 × {value} = {h1:.2f}. A unit increase raises the sum by 0.7 and lowers the difference by 0.7.",
    )


@figure(
    "Find the loss floor of a perfect copier",
    "Independent bits",
    range(1, 17),
    4,
    "Best limiting loss in nats per token",
    ["All positions", "Copy only"],
    "Copy the first bit at the very end. Every earlier target is an unseen fair bit. Why can a longer sequence raise the average loss with perfect copying?",
    kind="curve",
)
def tiny_gpt(n):
    floor = (n - 1) * log(2) / n
    return (
        [floor, 0],
        f"{n - 1} of {n} positions cost log 2 each. Best token accuracy on the balanced set is {(1 + 0.5 * (n - 1)) / n:.2%}. The copy position alone can reach 100%.",
    )


@figure(
    "Cool the next-token distribution",
    "Temperature",
    [i / 4 for i in range(1, 17)],
    1,
    "Sampling probability · all tokens retained",
    ["First", "Second", "Third"],
    "Keep the logits at log 4, log 2 and zero. Track how often the top token would be missed while sampling as the temperature increases.",
    kind="curve",
)
def decode(temp):
    weights = [v ** (1 / temp) for v in (4, 2, 1)]
    p = [w / sum(weights) for w in weights]
    return (
        p,
        f"The two lower-scoring tokens share {1 - p[0]:.1%} probability. Greedy decoding still selects the first token at every positive temperature.",
    )


@figure(
    "Count irreconcilable labels",
    "Class-one copies of A",
    range(7),
    1,
    "Training examples",
    ["Can be correct", "Must be wrong"],
    "Keep two class-zero copies of A and three unambiguous examples of B and C. A deterministic model must give every A the same prediction.",
)
def one_batch(k):
    best = 3 + max(2, k)
    return (
        [best, min(2, k)],
        f"Best accuracy is {best}/{5 + k} or {best / (5 + k):.1%}. The optimal probability of class one for A is {k / (2 + k):.3f}.",
    )


@figure(
    "Pass a signal through ten ReLU layers",
    "Layer count",
    range(11),
    4,
    "Expected second moment",
    ["Variance 1/n", "Variance 2/n"],
    "Start with second moment one. Compare two initializations under the assumptions of independent weights and symmetric pre-activations.",
    kind="curve",
)
def init_depth(depth):
    return (
        [0.5**depth, 1],
        f"At depth {depth}, the first rule retains {100 * 0.5**depth:.3g}% of the original second moment. The other rule compensates for the ReLU factor of one half in expectation.",
    )


@figure(
    "Change only a neighbor in the batch",
    "Offset on example 1",
    range(-10, 11),
    0,
    "First feature of example 0",
    ["Batch mean", "Row mean", "Batch-normalized", "Row-normalized"],
    "Add an offset to [5, 3]. Leave [1, 3] alone. At the offset that makes both first coordinates equal, the centered first feature has zero variance.",
)
def norm_axes(shift):
    center = (1 + 5 + shift) / 2
    delta = 1 - center
    out = delta / sqrt(delta**2 + 1e-5)
    row = -1 / sqrt(1 + 1e-5)
    return (
        [center, 2, out, row],
        f"Example 1 is now [{5 + shift}, {3 + shift}]. Batch variance for feature zero is {delta**2:g}. The row statistics of example 0 never depend on that change.",
    )


@figure(
    "Distinguish two kinds of shrinkage",
    "Positive initial weight",
    [x / 2 for x in range(1, 33)],
    8,
    "First-step decrease",
    ["Coupled Adam", "AdamW"],
    "Hold the explicit data gradient at zero, the rate at 0.05 and decay at 0.4. Start with empty moments and neglect tiny epsilon. Find where the two decreases match.",
    kind="curve",
)
def adam_decay(w):
    a = 0.05
    b = 0.05 * 0.4 * w
    return (
        [a, b],
        f"Coupled Adam removes {a / w:.2%} of this weight. AdamW removes {b / w:.2%} regardless of the starting magnitude.",
    )
