"""Prediction, computer vision, signal processing and recommendation."""

from cmath import exp as cexp
from math import cos, pi, radians, sin, sqrt
from statistics import mean, median, pstdev

from . import figure


@figure(
    "Stretch the slowest journey",
    "Duration of trip five (min)",
    range(12, 53, 2),
    32,
    "Prediction in minutes",
    ["Mean", "Median"],
    "The first four trips take 8, 9, 10 and 11 minutes. As the last trip gets slower, compare the two constant predictions under absolute error.",
    kind="curve",
)
def baseline(last):
    times = [8, 9, 10, 11, last]
    avg, mid = mean(times), median(times)

    def mae(point):
        return mean(abs(t - point) for t in times)

    return [
        avg,
        mid,
    ], f"MAE is {mae(avg):.2f} min for the mean and {mae(mid):.2f} min for the median."


@figure(
    "Zoom in on the size cutoff",
    "Size margin",
    [i / 40 for i in range(-8, 9)],
    0,
    "Added minutes",
    ["Tree rule", "ReLU ramp", "Difference in magnitude"],
    "Step across zero. The tree splits only when the margin becomes positive. The network changes gradually over an interval of width 0.2.",
)
def trees(margin):
    step = 4 if margin > 0 else 0
    ramp = min(4, max(0, 20 * margin + 2))
    error = abs(step - ramp)
    return [step, ramp, error], (
        "Both rules agree here. Try a margin closer to zero."
        if error == 0
        else f"The rules disagree by {error:g} min at this input. A dataset without nearby cases could hide the discrepancy."
    )


@figure(
    "Trade false alarms for missed defects",
    "Inspection threshold",
    [0.10, 0.25, 0.45, 0.70, 0.90, 0.95],
    0.7,
    "Cost units on five parts",
    ["False alarms", "Missed defects", "Total"],
    "A score at the threshold triggers inspection. A false alarm costs two, a miss eight. Find the cheapest threshold before checking its effect on workload.",
)
def threshold(t):
    scores = [0.90, 0.70, 0.45, 0.25, 0.10]
    bad = [1, 0, 1, 0, 0]
    fp = sum(s >= t and not b for s, b in zip(scores, bad))
    fn = sum(s < t and b for s, b in zip(scores, bad))
    return (
        [2 * fp, 8 * fn, 2 * fp + 8 * fn],
        f"Inspect {sum(s >= t for s in scores)} of 5 parts, with {fp} false alarms and {fn} missed defects. Total cost is 2 × {fp} + 8 × {fn}.",
    )


@figure(
    "Contaminate the reference window",
    "Highest idle reading",
    [22, 24, 26, 28, 30, 35, 40, 50, 60, 80, 100],
    30,
    "Spread in sensor units",
    ["Population SD", "Raw MAD"],
    "Replace the last observation and keep 18, 19, 20 and 21. How does a high idle reading affect a later anomaly score for 25?",
    kind="curve",
)
def anomalies(last):
    x = [18, 19, 20, 21, last]
    mid = median(x)
    mad = median(abs(n - mid) for n in x)
    return (
        [pstdev(x), mad],
        f"For 25, the ordinary z-score is {(25 - mean(x)) / pstdev(x):.2f}. The distance from the median in raw MAD units stays at {(25 - mid) / mad:g}.",
    )


@figure(
    "Change the contrast of the edge",
    "Right intensity",
    range(10),
    7,
    "Response of [−1, 0, 1] by start column",
    ["Column 0", "Column 1", "Column 2", "Column 3"],
    "The first three pixels stay at 2. Move the intensity on the right below 2 and predict what happens to the edge direction.",
)
def kernels(right):
    x = [2] * 3 + [right] * 3
    return (
        [x[i + 2] - x[i] for i in range(4)],
        f"The row is {x}. The largest absolute response is {abs(right - 2)}. Flat windows always give zero.",
    )


@figure(
    "Count the weights behind a label",
    "Number of classes",
    range(2, 11),
    5,
    "Trainable scalars",
    ["Convolution", "Classifier", "Combined"],
    "Keep four 3 × 3 filters with one input channel and a 6 × 6 pooled map. Watch the cost of adding one more class.",
    kind="curve",
)
def digits(k):
    conv = 4 * (3**2 + 1)
    head = k * (4 * 6**2 + 1)
    return (
        [conv, head, conv + head],
        f"The classifier accounts for {head / (head + conv):.1%} of all learned scalars. Each class adds 144 weights and one bias.",
    )


@figure(
    "Slide a defect mask away from the target",
    "Column shift",
    range(4),
    1,
    "Two rows of the image · 1 true, −1 predicted, 2 overlap",
    6,
    "Only the occupied rows of a 10 × 10 image are shown. Compare foreground overlap with accuracy across the whole image.",
    kind="grid",
)
def segment(shift):
    actual = set(range(3))
    predicted = set(range(shift, shift + 3))
    row = [
        2
        if i in actual & predicted
        else 1
        if i in actual
        else -1
        if i in predicted
        else 0
        for i in range(6)
    ]
    iou = len(actual & predicted) / len(actual | predicted)
    correct = 100 - 2 * len(actual ^ predicted)
    return (
        row * 2,
        f"Intersection is {2 * len(actual & predicted)} pixels. IoU is {iou:.2f}, while {correct} of 100 pixels still match.",
    )


@figure(
    "Budget a frozen feature cache",
    "Number of cached examples",
    [1, 2, 4, 6, 7, 8, 12, 16, 32, 64],
    6,
    "Float32 storage (KiB)",
    ["Six-class head", "Cached features"],
    "Each image contributes 128 stored activations. Find the smallest count at which the cache would exceed the classifier, including its biases.",
    kind="curve",
)
def transfer(n):
    head = 6 * (128 + 1) * 4
    cache = n * 128 * 4
    return (
        [head / 1024, cache / 1024],
        f"The cache takes {cache} bytes and the head takes {head}. The two combined use {(head + cache) / 1024:.3f} KiB.",
    )


@figure(
    "Pull a tone off its frequency bin",
    "Tone frequency (Hz)",
    [i / 10 for i in range(10, 21)],
    1.5,
    "One-sided amplitude · 16 samples at 8 Hz",
    ["DC", "0.5 Hz", "1 Hz", "1.5 Hz", "2 Hz", "2.5 Hz", "3 Hz", "3.5 Hz", "4 Hz"],
    "Compare a 1.5 Hz cosine with a 1.7 Hz cosine. The signal contains just one frequency even when several bins respond.",
)
def spectrum(frequency):
    samples = [cos(2 * pi * frequency * n / 8) for n in range(16)]

    def amplitude(k):
        coeff = sum(v * cexp(-2j * pi * k * n / 16) for n, v in enumerate(samples))
        return round(abs(coeff) * (1 if k in (0, 8) else 2) / 16, 6)

    amps = [amplitude(k) for k in range(9)]
    return (
        amps,
        f"The recording spans {2 * frequency:g} cycles. Its largest bin is at {amps.index(max(amps)) / 2:g} Hz. The displayed amplitudes use a rectangular window.",
    )


@figure(
    "Stop the training clock",
    "Last available index",
    range(2, 10),
    5,
    "Label availability · rows are targets 4 through 9",
    2,
    "The left column marks targets assigned to the fitting split. The right marks labels actually observed by the chosen time. Compare the columns at origin 5.",
    kind="grid",
)
def forecast(origin):
    statuses = [
        int(b) for target in range(4, 10) for b in (target < 7, target <= origin)
    ]
    safe = sum(target <= origin for target in range(4, 7))
    return (
        statuses,
        f"{safe} of 3 proposed fitting labels are available. Using the rest would leak {3 - safe} future labels into a model frozen at index {origin}.",
    )


@figure(
    "Choose where the sensor restarts",
    "Reset before",
    ["No reset", "Input 2", "Input 3", "Input 4"],
    "Input 3",
    "State after each input",
    ["Input 4 at t=1", "Input 8 at t=2", "Input 2 at t=3", "Input 0 at t=4"],
    "The recurrence averages the previous state with each incoming value. How much earlier information survives at time four?",
)
def recurrent(reset):
    current = 0
    states = []
    for i, x in enumerate((4, 8, 2, 0), 1):
        if reset == f"Input {i}":
            current = 0
        current = (current + x) / 2
        states.append(current)
    return (
        states,
        f"The final state is {current:g}. The uninterrupted result is 1.75, a difference of {abs(current - 1.75):g}.",
    )


@figure(
    "Make two sensors share noise",
    "Noise correlation",
    [i / 10 for i in range(-10, 11)],
    0,
    "Noise variance",
    ["One sensor", "Two-sensor mean"],
    "Give each sensor variance 16. Vary their correlation from perfectly opposing errors to identical errors and look for the point where averaging stops helping.",
    kind="curve",
)
def denoise(rho):
    variance = 16 * (1 + rho) / 2
    return (
        [16, variance],
        f"The average has standard deviation {sqrt(variance):.3f}. Shared disturbances add a covariance term of {16 * rho:.2f} to each off-diagonal of the covariance matrix.",
    )


@figure(
    "Move a student through the embedding space",
    "First coordinate",
    [i / 2 for i in range(-4, 9)],
    2,
    "Predicted workshop scores",
    ["A", "B", "C"],
    "Keep the second coordinate at 1 and the workshops fixed. Find a point where A and B tie, then see when C is preferred.",
    kind="curve",
)
def factors(x):
    scores = [x + 1, 2 * x, 1 - x]
    winners = [name for name, s in zip("ABC", scores) if s == max(scores)]
    return (
        scores,
        f"Highest score for [{x:g}, 1] goes to {' and '.join(winners)}. Only B ignores the fixed second coordinate.",
    )


@figure(
    "Increase magnitude without rotating",
    "Length of A",
    [1, 2, 3, 4, 5, 6, 8, 10, 12],
    10,
    "Dot products with [3, 4]",
    ["Item A", "Item B", "Item C"],
    "Item A points horizontally. Keep B at [1.5, 2] and C at [−3, −4]. Find where dot product and cosine first disagree on the winner.",
)
def cosine(length):
    scores = [3 * length, 12.5, -25]
    return (
        scores,
        f"Dot product selects {'A' if scores[0] > scores[1] else 'B'}. Cosine scores stay at 0.6, 1 and −1, so B keeps the best direction.",
    )


@figure(
    "Rotate the tutorial query",
    "Query angle (degrees)",
    range(0, 181, 15),
    0,
    "Inner product with each unit vector",
    ["ID 204", "ID 821", "ID 106", "ID 450"],
    "Turn a unit query from the positive horizontal axis toward the left. Compare insertion positions with the two tutorial IDs that should be displayed.",
)
def faiss_search(degrees):
    x, y = cos(radians(degrees)), sin(radians(degrees))
    scores = [round(z, 7) for z in (y, 0.8 * x + 0.6 * y, x, -x)]
    order = sorted(range(4), key=lambda i: -scores[i])[:2]
    ids = [204, 821, 106, 450]
    return (
        scores,
        f"Rows {order[0]} and {order[1]} lead. Display IDs {ids[order[0]]} and {ids[order[1]]}. This illustration breaks ties in insertion order.",
    )


@figure(
    "Make room for another recommendation",
    "Display limit",
    range(1, 5),
    3,
    "Eligible list after filtering",
    ["Precision", "Recall"],
    "Remove completed items A and C first. Increase the display limit from one to four. Can recall fall when you keep the earlier recommendations?",
)
def ranking(k):
    items = ["B", "D", "E", "F"][:k]
    hits = sum(item in "BEF" for item in items)
    return (
        [hits / k, hits / 3],
        f"Display {', '.join(items)}. The list contains {hits} of 3 relevant items in {k} available slots.",
    )
