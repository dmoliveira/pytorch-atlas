"""Convolution, recurrence, representation learning and graph propagation."""

from itertools import permutations
from math import exp, log, sqrt, tanh

from . import figure


@figure(
    "Shift the stroke one pixel at a time",
    "Pixel shift",
    range(5),
    0,
    "Two-pixel average pools",
    ["Left", "Middle", "Right"],
    "Start with two adjacent bright pixels in a six-pixel row. The final readout weights are 2, 0 and −1. Track the sum of the pools and the classification score separately.",
)
def lenet(shift):
    pixels = [int(i in [shift, shift + 1]) for i in range(6)]
    pools = [sum(pixels[i : i + 2]) / 2 for i in (0, 2, 4)]
    score = 2 * pools[0] - pools[2]
    return (
        pools,
        f"Input {pixels}. The pooled sum stays at {sum(pools):g}. The weighted readout gives {score:g}.",
    )


@figure(
    "Cancel an identity connection",
    "Branch coefficient",
    [i / 10 for i in range(-15, 6)],
    -0.5,
    "Derivative after four layers",
    ["Plain layers", "Residual layers"],
    "Compare a⁴ with (1 + a)⁴. Find a coefficient where the identity path vanishes completely and another where the two networks agree.",
    kind="curve",
)
def residual(a):
    return (
        [a**4, (1 + a) ** 4],
        f"The residual stack multiplies by {1 + a:.1f} at each layer. The four-layer derivative is {(1 + a) ** 4:.4g}.",
    )


@figure(
    "Reveal what a positive heat map hides",
    "Map to display",
    ["Activation A", "Activation B", "Signed evidence", "After ReLU"],
    "Signed evidence",
    "Two-by-two spatial contributions",
    2,
    "Combine map A with weight 0.5 and map B with weight −0.25. Inspect the top right cell before and after applying ReLU.",
    kind="grid",
)
def gradcam(stage):
    a, b = [2, 1, 0, 3], [0, 4, 0, 2]
    raw = [0.5 * x - 0.25 * y for x, y in zip(a, b)]
    modes = {
        "Activation A": a,
        "Activation B": b,
        "Signed evidence": raw,
        "After ReLU": [max(x, 0) for x in raw],
    }
    return (
        modes[stage],
        f"Displayed cells sum to {sum(modes[stage]):g}. The signed total is {sum(raw):g}. Discarding the negative top right entry raises that total.",
    )


@figure(
    "Read pixels in patch order",
    "Patch",
    ["Top left", "Top right", "Bottom left", "Bottom right"],
    "Top left",
    "Selected pixels in a 4 × 4 image",
    4,
    "The pixel values run from 0 to 15 in row-major order. The grid shows the selection mask. Gather the active cells row by row to build a patch token.",
    kind="grid",
)
def patches(which):
    start = (8 if "Bottom" in which else 0) + (2 if "right" in which else 0)
    patch = [start + d for d in (0, 1, 4, 5)]
    diff = patch[1] + patch[3] - patch[0] - patch[2]
    return (
        [int(i in patch) for i in range(16)],
        f"Pixels {patch} give a sum of {sum(patch)} and right minus left of {diff}. Flattening the whole image first would join the wrong neighbors.",
    )


@figure(
    "Run beyond the linear approximation",
    "Recurrent steps",
    range(13),
    10,
    "State after starting from 0.001",
    ["Linear estimate", "Actual tanh"],
    "Repeatedly apply tanh(2h). The derivative at the zero trajectory doubles at every step. Compare its local forecast with a small but finite change.",
    kind="curve",
)
def through_time(steps):
    state = 0.001
    for _ in range(steps):
        state = tanh(2 * state)
    predicted = 0.001 * 2**steps
    return (
        [predicted, state],
        f"The local sensitivity at zero is {2**steps}. The finite perturbation misses its linear forecast by {abs(predicted - state):.4g}.",
    )


@figure(
    "Expose a hidden memory",
    "Step",
    range(4),
    1,
    "Cell memory and visible state",
    ["Cell", "Visible output"],
    "Start with memory two and a closed output gate. At steps one and two the output gate stays closed. Open it at step three and compare what was stored with what emerges.",
)
def lstm_cell(t):
    memory = 2
    visible = 0
    for forget, write, candidate, output in [
        (0.5, 1, 0.5, 0),
        (1, 0, -0.8, 0),
        (0.8, 0, 0.2, 1),
    ][:t]:
        memory = forget * memory + write * candidate
        visible = output * tanh(memory)
    return (
        [memory, visible],
        f"Memory is {memory:g}. The output gate is {'open' if t == 3 else 'closed'}, giving visible state {visible:.4f}.",
    )


@figure(
    "Replay the same decoder two ways",
    "Tokens generated",
    range(1, 4),
    2,
    "Matches so far · 1 correct, −1 wrong, 0 pending",
    3,
    "The top row receives the true previous token. The bottom row feeds the prediction back in. The three target tokens are 3, 1 and 2.",
    kind="grid",
)
def seq2seq(t):
    target = [3, 1, 2]
    forced = [2, 1, 2]
    free = [2, 3, 1]
    flags = [
        (1 if token == target[i] else -1) if i < t else 0
        for run in (forced, free)
        for i, token in enumerate(run)
    ]
    return (
        flags,
        f"Forced prefix {forced[:t]}. Free prefix {free[:t]}. Both already failed exact matching on the first token.",
    )


@figure(
    "Give padding a very large score",
    "Padding score",
    range(-4, 11),
    4,
    "Context coordinates",
    ["Masked x", "Masked y", "No mask x", "No mask y"],
    "Real states [2, 0] and [0, 4] receive relative weights 1 and 3. Padding has vector [90, 90]. How much does its raw score matter after masking?",
)
def alignment(score):
    z = exp(score)
    return (
        [0.5, 3, (2 + 90 * z) / (4 + z), (12 + 90 * z) / (4 + z)],
        f"Without masking, padding takes {z / (4 + z):.2%} of the probability. With masking, the context stays [0.5, 3] even at a score of ten.",
    )


@figure(
    "Change what counts as background",
    "Negative occurrences",
    range(1, 10),
    1,
    "Optimal score for an isolated pair",
    ["Log odds"],
    "Hold the number of positive observations at three. Increase how often the same pair occurs in the negative sample and watch the optimal sign.",
    kind="curve",
)
def skipgram(neg):
    return (
        [log(3 / neg)],
        f"The optimal positive probability is 3 / {3 + neg} = {3 / (3 + neg):.3f}. Score zero means the two kinds of evidence have equal counts.",
    )


@figure(
    "Give a second valid passage more weight",
    "Weight on passage 2",
    range(1, 13),
    2,
    "Loss in nats",
    ["Only passage 1 counts", "Both 1 and 2 count"],
    "Keep passage weights 0 and 1 at two and six. Increase the last weight. Compare a single accepted answer with an objective that credits probability on either valid passage.",
    kind="curve",
)
def towers(w):
    total = 2 + 6 + w
    p = 6 / total
    both = (6 + w) / total
    return (
        [-log(p), -log(both)],
        f"Passage 1 gets {p:.1%}. The two valid passages together receive {both:.1%}. The two losses move in opposite directions.",
    )


@figure(
    "Close the ranking gap",
    "Saved item minus comparison item",
    [i / 2 for i in range(-10, 11)],
    -2,
    "Gradient with respect to each score",
    ["Saved item", "Comparison"],
    "Increase the relative score of the saved item. A descent step subtracts these gradients. Which pairs receive most of the training effort?",
    kind="curve",
)
def pairwise(gap):
    p = 1 / (1 + exp(-gap))
    return (
        [p - 1, 1 - p],
        f"Preference probability is {p:.3f}. The loss is {-log(p):.4f} nats. The gradient sum is zero because only the difference matters.",
    )


@figure(
    "Separate a positive pair from distractors",
    "Temperature",
    [0.05, 0.1, 0.2, 0.25, 0.4, 0.5, 0.75, 1, 1.5, 2],
    0.5,
    "Softmax mass for anchor A₁",
    ["Self", "Partner A₂", "B₁", "B₂"],
    "Use similarities 0.8 for the partner and 0.2 for the other views. Lower the temperature and check that the anchor itself never enters the denominator.",
)
def contrastive(temp):
    weight = exp(-0.6 / temp)
    p = 1 / (1 + 2 * weight)
    return (
        [0, p, weight * p, weight * p],
        f"The correct partner has probability {p:.4f}. The loss is {-log(p):.5f} nats. With equal similarities all three permitted candidates would tie.",
    )


@figure(
    "Trace every walk on the sensor path",
    "Mixing rounds",
    range(10),
    2,
    "Signal on each node",
    ["Sensor 0", "Sensor 1", "Sensor 2", "Sensor 3"],
    "Start with a pulse at sensor 0. Each round applies the symmetric degree normalization with self-loops. Find the first nonzero reading at the far end.",
)
def gcn(rounds):
    degree = [2, 3, 3, 2]
    x = [1, 0, 0, 0]
    for _ in range(rounds):
        x = [
            sum(x[j] / sqrt(degree[i] * degree[j]) for j in range(4) if abs(i - j) <= 1)
            for i in range(4)
        ]
    return (
        x,
        f"Sensor 3 reads {x[3]:.5f}. The sum of the four readings is {sum(x):.5f}. Symmetric normalization preserves a degree-weighted sum instead of the ordinary total.",
    )


@figure(
    "Sort the station file",
    "Order in file",
    ["".join(order) for order in permutations("ABC")],
    "CAB",
    "Difference from the expected sum if only features move",
    ["Row 0", "Row 1", "Row 2"],
    "Keep the old adjacency and reorder only the readings. Try reversing the path. Which incorrect tests can pass because a particular reordering preserves all the edges?",
)
def equivariance(order):
    x = dict(A=2, B=5, C=11)
    expected = dict(A=7, B=18, C=16)
    values = [x[k] for k in order]
    broken = [sum(values[:2]), sum(values), sum(values[1:])]
    diff = [v - expected[k] for v, k in zip(broken, order)]
    return (
        diff,
        f"Expected sums are {[expected[k] for k in order]}. The mismatched calculation gives {broken}. "
        + (
            "A mismatch is visible."
            if any(diff)
            else "This ordering preserves the graph."
        ),
    )


@figure(
    "Mask one weather station",
    "Removed sender",
    ["None", "Valley", "Local", "Ridge"],
    "None",
    "Contribution to the weighted forecast",
    ["Valley", "Local", "Ridge"],
    "The unnormalized weights are 1, 2 and 1. Remove one sender and renormalize. Can you remove the largest contributor and keep the forecast unchanged?",
)
def gat(remove):
    weights = [
        0 if name == remove else w
        for name, w in zip(("Valley", "Local", "Ridge"), (1, 2, 1))
    ]
    pieces = [w * x / sum(weights) for w, x in zip(weights, (2, 6, 10))]
    return (
        pieces,
        f"Remaining weight is {sum(weights)}. The forecast is {sum(pieces):.3f}. Each bar includes its share of the new denominator.",
    )


@figure(
    "Trace a labeled receiver’s neighborhood",
    "Message-passing rounds",
    range(4),
    1,
    "Input rows that can reach the label at node 0",
    4,
    "Read nodes 0–3 on the top row and 4–7 below. Each group is fully connected, with a single bridge from 3 to 4. A one means the feature could matter.",
    kind="grid",
)
def node_labels(steps):
    active = {0}
    for _ in range(steps):
        active = {
            v for u in active for v in range(8) if u // 4 == v // 4 or {u, v} == {3, 4}
        }
    return (
        [int(i in active) for i in range(8)],
        f"Potential inputs now include {sorted(active)}. Only the training labels at zero and seven enter the loss.",
    )
