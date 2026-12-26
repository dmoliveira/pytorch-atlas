"""Tensor operations, gradients, input pipelines and training."""

from math import exp, log
from statistics import mean, pstdev

from . import figure


@figure(
    "Move a single reading",
    "Final reading (°C)",
    range(10, 35),
    22,
    "Deviation from probe A’s mean (°C)",
    ["0 s", "5 s", "10 s"],
    "Keep the first two readings at 16 and 19. Predict which bars move when you change only the last one.",
)
def shapes(last):
    row = [16, 19, last]
    center = mean(row)
    return [x - center for x in row], (
        f"The mean is {center:.2f} °C. Relative to the original row, each untouched reading shifts by {(19 - center):+.2f} °C after centering."
    )


@figure(
    "Find a crop inside its parent",
    "First column",
    range(3),
    1,
    "Selected entries in a 3 × 4 tensor",
    4,
    "Slide a two-column crop along the last two rows. Colored cells belong to the crop. Read the storage positions from left to right.",
    kind="grid",
)
def strides(col):
    selected = [4 + col + row * 4 + step for row in range(2) for step in range(2)]
    return [int(i in selected) for i in range(12)], (
        f"Offset {selected[0]}. Positions {selected[0]}, {selected[1]}, {selected[2]} and {selected[3]}. Advancing one row still costs four storage positions."
    )


@figure(
    "Detect an offset on the wrong axis",
    "Offset shape",
    ["[3]", "[3, 1, 1]", "[1, 3, 1, 1]"],
    "[3]",
    "Change per entry · channels × columns",
    3,
    "Each row is one color channel at a fixed image height. Apply [0, 4, 0] to an image three pixels wide. Which shapes change the green channel across the whole row?",
    kind="grid",
)
def broadcast(shape):
    if shape == "[3]":
        return (
            [0, 4, 0] * 3,
            "The bare vector follows the width. Every channel gets a change in the middle column.",
        )
    return [0, 0, 0, 4, 4, 4, 0, 0, 0], (
        "The last two singleton axes let green span height and width. All three options add 12 to this slice, so the sum cannot catch the mistake."
    )


@figure(
    "Find the slower workstation",
    "Panels in one order",
    range(11),
    4,
    "Minutes per order",
    ["Cutting", "Assembly"],
    "Fix the order at two brackets. Cutting costs two minutes per panel, assembly one. Include the setup time at both stations.",
    kind="curve",
)
def matmul(panels):
    cutting = 2 * panels + 2 + 5
    assembly = panels + 3 * 2 + 2
    diff = cutting - assembly
    note = (
        "The stations tie."
        if not diff
        else f"{'Cutting' if diff > 0 else 'Assembly'} takes {abs(diff)} min longer."
    )
    return [cutting, assembly], f"Total serial time is {cutting + assembly} min. {note}"


@figure(
    "Separate a loss from its slope",
    "Circumference (m)",
    [n / 4 for n in range(4, 17)],
    2,
    "Four rotations · target 10 m",
    ["Squared error", "Derivative"],
    "Trace the two curves toward the minimum. At equal loss on opposite sides, which way should the estimate move?",
    kind="curve",
)
def autograd(w):
    residual = 4 * w - 10
    g = 8 * residual
    direction = (
        "increase the estimate"
        if g < 0
        else "decrease the estimate"
        if g
        else "leave the estimate unchanged"
    )
    return [
        residual**2,
        g,
    ], f"The wheel covers {4 * w:g} m. Gradient descent would {direction}."


@figure(
    "Watch the sign of the error",
    "Learning rate",
    [0, 0.1, 0.2, 0.375, 0.5, 0.6, 0.8, 1.0, 1.05, 1.1],
    0.8,
    "Signed error after each update",
    ["Start", "Step 1", "Step 2", "Step 3", "Step 4", "Step 5"],
    "Locate three different behaviors. Find a rate that lands on the target, one that alternates forever and one that moves farther away.",
)
def descent(rate):
    factor = 1 - 2 * rate
    errors = [-4 * factor**t for t in range(6)]
    return (
        errors,
        f"Each step multiplies the error by {factor:g}. Squared loss moves from 16 to {errors[-1] ** 2:.4g} in five steps.",
    )


@figure(
    "Test the weight of the last example",
    "Last derivative",
    range(-4, 13),
    8,
    "Derivative used for the update",
    ["Per image", "Per group"],
    "There are two groups of two images and a final group of one. Keep their first two means at −3 and −2. Look for conflicting signs.",
    kind="curve",
)
def accumulate(last):
    correct = (-6 - 4 + last) / 5
    naive = (-3 - 2 + last) / 3
    return [correct, naive], (
        "The two averages send the parameter in opposite directions."
        if correct * naive < 0
        else f"The final image gets weight 1/5 or 1/3. The group average differs from the image average by {naive - correct:+.3f}."
    )


@figure(
    "Raise a single logit",
    "Score for B",
    range(96, 109),
    101,
    "Softmax probability",
    ["A", "B", "C"],
    "Hold A at 102 and C at 100. Change B alone, then compare with the common shift in the quick check.",
)
def stability(score):
    logits = [102, score, 100]
    weights = [exp(x - max(logits)) for x in logits]
    p = [q / sum(weights) for q in weights]
    return (
        p,
        f"Cross-entropy for target B is {-log(p[1]):.4f} nats. A and C keep the same probability ratio of {exp(2):.3f}.",
    )


@figure(
    "Decide which records survive",
    "Required fields",
    ["Speed only", "Both", "Treat zero as missing"],
    "Both",
    "Rows retained · 1 means included",
    ["007", "010", "032"],
    "All three machines reported speed. One temperature is missing and another equals zero. Try the faulty policy that also discards zeros.",
)
def tables(rule):
    temps = [21, None, 0]
    keep = [
        int(rule == "Speed only" or (t is not None and (rule == "Both" or t != 0)))
        for t in temps
    ]
    count = sum(keep)
    return (
        keep,
        f"Keep {count} of 3 rows. Failures among them total {keep[1]}. Machine 032 supplied a real 0 °C reading.",
    )


@figure(
    "Let a held-out value leak into the fit",
    "Held-out observation",
    range(4, 25, 2),
    10,
    "Standardized value of training observation 2",
    ["Training fit", "Leaky fit"],
    "Fit on 2 and 6, then try including one test observation. Which training representation stays fixed when a test value changes?",
    kind="curve",
)
def splits(held):
    all_rows = [2, 6, held]
    leaky = (2 - mean(all_rows)) / pstdev(all_rows)
    return (
        [-1, leaky],
        f"The training mean stays at 4. Including the held-out row would move the mean to {mean(all_rows):.2f}.",
    )


@figure(
    "Make padding visible",
    "Batch pairing",
    ["One batch", "Adjacent", "Crossed", "Extremes"],
    "Adjacent",
    "Padding slots per message",
    ["Length 2", "Length 3", "Length 8", "Length 9"],
    "Keep all four messages. Compare a single batch with pairing 2 and 3, pairing 2 and 8, or pairing 2 and 9.",
)
def batches(pairing):
    lengths = [2, 3, 8, 9]
    widths = {
        "One batch": [9] * 4,
        "Adjacent": [3, 3, 9, 9],
        "Crossed": [8, 9, 8, 9],
        "Extremes": [9, 8, 8, 9],
    }[pairing]
    pads = [w - n for w, n in zip(widths, lengths)]
    return (
        pads,
        f"Total padding is {sum(pads)} slots. {sum(lengths) / sum(widths):.1%} of the allocated positions carry real data.",
    )


@figure(
    "Find the readers with extra work",
    "Records",
    range(8, 22),
    13,
    "Records per worker",
    ["Worker 0", "Worker 1", "Worker 2", "Worker 3"],
    "Assign each record to its ID modulo four. Slide one record at a time and predict which reader grows next.",
)
def streams(n):
    counts = [len(range(w, n, 4)) for w in range(4)]
    return (
        counts,
        f"Worker 2 owns {', '.join(map(str, range(2, n, 4)))}. The next record would go to worker {n % 4}.",
    )


@figure(
    "Move the slope off its optimum",
    "Slope",
    [k / 4 for k in range(2, 19)],
    2.5,
    "Mean squared error at intercept 3",
    ["MSE"],
    "Fit the three readings at −1, 0 and 1. Can any slope remove the middle residual while the intercept is fixed?",
    kind="curve",
)
def regression(slope):
    r = [2 - slope, 1, slope - 3]
    return (
        [mean(v**2 for v in r)],
        f"Residuals are {r[0]:g}, 1 and {r[2]:g}. The MSE derivative with respect to slope is {2 * (r[2] - r[0]) / 3:.3f}.",
    )


@figure(
    "Build a peak out of two straight ramps",
    "Sum of the two inputs",
    [k / 10 for k in range(21)],
    1,
    "Hidden responses and output",
    ["First unit", "Twice second", "Difference"],
    "The second unit wakes up above one. Compare the difference curve with the positive XOR cases at sum one.",
    kind="curve",
)
def nonlinear(total):
    twice = 2 * max(0, total - 1)
    score = total - twice - 0.5
    return (
        [total, twice, total - twice],
        f"Subtracting the 0.5 bias threshold gives score {score:.2f}. A strictly positive rule returns class {int(score > 0)}.",
    )


@figure(
    "Keep the dropout expectation steady",
    "Drop probability",
    [0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8],
    0.25,
    "Value for input activation 6",
    ["Survivor", "Mean and evaluation"],
    "The survivors grow when drops become more frequent. Can you keep the average fixed with fewer surviving activations?",
    kind="curve",
)
def modes(p):
    retained = 6 / (1 - p)
    return (
        [retained, 6],
        f"A survivor contributes {retained:.3g} with probability {1 - p:.0%}. Training variance is {36 * p / (1 - p):.2f} while evaluation variance from dropout is zero.",
    )


@figure(
    "Swap two feature columns",
    "Temperature (°C)",
    range(0, 41, 2),
    20,
    "Linear layer output",
    ["Expected order", "Swapped order"],
    "Use coefficients 2 and −0.5, bias 1 and a scaled speed of 6. Find the one temperature where the bad feature order would go unnoticed.",
    kind="curve",
)
def checkpoints(temp):
    expected = 2 * temp - 0.5 * 6 + 1
    swapped = 2 * 6 - 0.5 * temp + 1
    return (
        [expected, swapped],
        f"The two predictions differ by {abs(expected - swapped):g}. Use test inputs with different values in the two fields.",
    )
