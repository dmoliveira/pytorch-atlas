"""Transformers, accelerators, distributed learning and experiment design."""

from itertools import product
from math import exp
from statistics import mean

from . import figure


@figure(
    "Move a word between slots",
    "Token in every row",
    ["go", "now", "pad"],
    "now",
    "Token plus position · rows are slots 0–3",
    2,
    "Place the same token in every slot before masking. Select padding and compare the resulting rows with the position table.",
    kind="grid",
)
def tokens(token):
    a, b = {"go": (2, 1), "now": (-1, 3), "pad": (0, 0)}[token]
    encoded = [v for x, y in [(0, 0), (1, 0), (0, 2), (1, 2)] for v in (a + x, b + y)]
    return (
        encoded,
        f"The token contributes [{a}, {b}] everywhere. At slot two the combined vector is [{a}, {b + 2}]. The difference between slots two and zero stays [0, 2].",
    )


@figure(
    "Reverse the query direction",
    "First query coordinate",
    range(-6, 7),
    2,
    "Attention weight",
    ["Key A", "Key B", "Key C"],
    "Keep the keys and scalar values fixed. Pass the query through zero and see which sender loses its advantage.",
)
def attention(q):
    logits = [0, q / 2, q]
    weights = [exp(s - max(logits)) for s in logits]
    probs = [w / sum(weights) for w in weights]
    value = sum(w * v for w, v in zip(probs, [10, 20, 40]))
    return (
        probs,
        f"Scaled scores are [0, {q / 2:g}, {q}]. The weighted output is {value:.3f}, between the smallest and largest allowed values.",
    )


@figure(
    "Add copies of a padded row",
    "Extra padding rows",
    range(9),
    1,
    "Pooled second coordinate",
    ["All rows", "Zero then mean", "Masked mean"],
    "Two real words have second coordinates 1 and 5. Give each padding row value −3. Is replacing padding with zeros enough?",
    kind="curve",
)
def encoder(n):
    return (
        [(6 - 3 * n) / (n + 2), 6 / (n + 2), 3],
        f"The full denominator is {2 + n}, but the valid count is two. Only the masked rule uses that count as padding grows.",
    )


@figure(
    "Move the last hidden feature",
    "Third coordinate",
    range(-4, 7),
    3,
    "Class probability",
    ["Class 0", "Class 1"],
    "Hold the first two coordinates at 2 and −1. The first logit stays at one. Find the feature value where the two labels tie.",
    kind="curve",
)
def tiny_bert(z):
    p = 1 / (1 + exp(1 - z))
    return (
        [1 - p, p],
        f"Logits are [1, {z}]. The odds for class 1 are {exp(z - 1):.3g} to one. The encoder stays fixed in this illustration.",
    )


@figure(
    "Budget the image batch",
    "Images per batch",
    [1, 2, 4, 8, 16, 32, 64, 128],
    32,
    "Image storage (MiB)",
    ["Gray · float32", "RGB · float32", "RGB · float16"],
    "Each image is 64 × 64. Compare the effect of doubling the batch with adding two channels or halving the element size.",
)
def devices(batch):
    gray = batch * 64**2 * 4 / (1024**2)
    return (
        [gray, gray * 3, gray * 1.5],
        f"The float32 RGB images occupy {batch * 64**2 * 4 * 3:,} bytes. Labels, model parameters and intermediate activations need their own budget.",
    )


@figure(
    "Choose the timer boundaries",
    "Jobs submitted together",
    range(1, 11),
    2,
    "Elapsed milliseconds",
    ["Submission", "Wait at end", "Isolated block"],
    "A device is busy for 4 ms when you start. Each new job takes 3 ms and host submission takes 0.2 ms. Compare unsynchronized timing, an end-only wait and waiting on both sides.",
    kind="curve",
)
def timing(n):
    submit = 0.2 * n
    total = 4 + 3 * n
    isolated = 0.2 + 3 * n
    return (
        [submit, total, isolated],
        f"End-only timing includes 4 ms of prior work. After a clean start the first submission costs 0.2 ms and later submissions overlap. The isolated average is {isolated / n:.3f} ms per job.",
    )


@figure(
    "Inspect rounding at a power of two",
    "Exponent",
    range(11),
    0,
    "Spacing above the base value",
    ["Float16", "Bfloat16"],
    "The base is two raised to the selected exponent. Float16 stores ten fraction bits and bfloat16 stores seven. Track the smallest representable increase.",
    kind="curve",
)
def precision(e):
    base = 2**e
    return (
        [base / 1024, base / 128],
        f"Just above {base}, the next values are {base + base / 1024:.10g} in float16 and {base + base / 128:.10g} in bfloat16. The spacings differ by a factor of eight.",
    )


@figure(
    "Amortize model load time",
    "Predictions per process",
    range(0, 101, 5),
    10,
    "Illustrative elapsed time (ms)",
    ["CPU only", "CPU and NE allowed"],
    "Follow the two hypothetical policies until their total costs cross. These are arithmetic examples. Actual processor placement requires a trace.",
    kind="curve",
)
def coreml(n):
    cpu = 20 + 3 * n
    ne = 80 + n
    diff = cpu - ne
    return [cpu, ne], (
        "The extra 60 ms of loading has just paid for itself."
        if diff == 0
        else f"With {n} predictions, the {'second' if diff > 0 else 'first'} policy finishes {abs(diff)} ms earlier in this model."
    )


@figure(
    "Allocate seven records to equal-length ranks",
    "Number of ranks",
    range(1, 8),
    3,
    "Visits per record under padding",
    [f"ID {i}" for i in range(7)],
    "Pad the shuffled order [5, 1, 6, 0, 3, 2, 4] by repeating its prefix. Look for IDs that get twice the weight of their peers.",
)
def sampler(ranks):
    order = [5, 1, 6, 0, 3, 2, 4]
    padded = order + order[: (-len(order)) % ranks]
    return (
        [padded.count(i) for i in range(7)],
        f"Each rank receives {len(padded) // ranks} indices. Padding repeats {len(padded) - 7} positions. Dropping the tail would exclude {7 % ranks} of the seven records.",
    )


@figure(
    "Move the largest shard to a different reader",
    "Swap file 4 with",
    ["No swap", "File 5", "File 6", "File 7"],
    "No swap",
    "Decode seconds per reader",
    ["Reader 0", "Reader 1", "Reader 2", "Reader 3"],
    "Swap the ten-second file with one two-second file. Every reader still handles two files. Watch what happens to the time the last reader finishes.",
)
def shards(swap):
    costs = [12, 2, 2, 2, 10, 2, 2, 2]
    j = 4 if swap == "No swap" else int(swap[-1])
    costs[j], costs[4] = costs[4], costs[j]
    loads = [sum(costs[i::4]) for i in range(4)]
    return (
        loads,
        f"The longest reader takes {max(loads)} seconds. Idealized utilization is {sum(loads) / (4 * max(loads)):.1%} of the available reader time.",
    )


@figure(
    "Break the equal-batch assumption",
    "Images on rank 1",
    range(1, 9),
    2,
    "Parameter after one SGD step",
    ["Equal rank weights", "Equal image weights"],
    "Rank 0 keeps two images with mean derivative −5. Rank 1 has mean −25. Start at zero with learning rate 0.02. Which rule reproduces the global image mean?",
    kind="curve",
)
def parallel(n):
    per_rank = 0.02 * (5 + 25) / 2
    per_image = 0.02 * (2 * 5 + n * 25) / (n + 2)
    return (
        [per_rank, per_image],
        f"Rank 1 supplies {n / (n + 2):.1%} of the images. Its local mean should be multiplied by {2 * n / (n + 2):.3g} before a two-rank average.",
    )


@figure(
    "Combine site reports",
    "False alarms at B",
    range(13),
    8,
    "F1 score",
    ["Mean of site F1", "Pooled F1"],
    "Keep site A perfect on two hits. Site B has eight hits and four misses. Compare the two summaries as false alarms grow.",
    kind="curve",
)
def metrics(fp):
    local_b = 16 / (16 + fp + 4)
    pooled = 20 / (20 + fp + 4)
    return (
        [(1 + local_b) / 2, pooled],
        f"B has F1 of {local_b:.3f}. Pooling the counts gives 20 / {24 + fp}. The site mean gives half the weight to the smaller site.",
    )


@figure(
    "Add one difficult initialization",
    "Fourth fast-rate error",
    [i / 100 for i in range(5, 66, 4)],
    0.29,
    "MSE difference · fast minus slow",
    ["Seed 0", "Seed 1", "Seed 2", "Seed 3", "Mean"],
    "Keep the fourth slow-rate error at 0.25. How high must the fast-rate error climb to erase its advantage across all four runs?",
)
def sweep(fast):
    differences = [-0.1, 0.03, -0.17, fast - 0.25]
    delta = round(mean(differences), 6)
    return differences + [
        delta
    ], f"The fast rate wins {sum(x < 0 for x in differences)} pairs. " + (
        "The averages tie."
        if delta == 0
        else f"The {'fast' if delta < 0 else 'slow'} rate has lower average error by {abs(delta):.3f}."
    )


@figure(
    "Scrub through training and validation",
    "Optimizer update",
    range(10, 51, 10),
    30,
    "Mean squared error",
    ["Training", "Validation"],
    "Select the best validation checkpoint. Then move forward until patience of two checks would stop the run.",
    kind="curve",
)
def plots(step):
    train = [0.35, 0.2, 0.11, 0.07, 0.04]
    val = [0.3, 0.15, 0.12, 0.14, 0.13]
    i = step // 10 - 1
    best = min(range(i + 1), key=lambda j: val[j])
    stale = i - best
    return (
        [train[i], val[i]],
        f"Best so far at update {10 * (best + 1)}. Checks without improvement total {stale} of 2. "
        + ("Stop and restore the best checkpoint." if stale >= 2 else "Keep training."),
    )


@figure(
    "Enumerate the bootstrap draws",
    "Draw number",
    range(1, 28),
    3,
    "Paired error difference (min)",
    ["First", "Second", "Third", "Mean"],
    "Three orders have differences −2, 1 and −2. Step through the 27 ordered ways to draw three indices with replacement. Which means are rare?",
)
def uncertainty(i):
    draws = list(product(range(3), repeat=3))
    means = [mean([-2, 1, -2][j] for j in d) for d in draws]
    indices = draws[i - 1]
    avg = means[i - 1]
    return (
        [[-2, 1, -2][j] for j in indices] + [avg],
        f"Indices {indices} give mean {avg:g} min. This mean occurs in {means.count(avg)} of the 27 draws.",
    )


@figure(
    "Test a distance change in production",
    "Distance (km)",
    range(0, 13),
    8,
    "Predicted travel time (min)",
    ["Correct mapping", "Columns reversed"],
    "Hold the stop count at one. Check both the current value and how many minutes the prediction changes per additional kilometer.",
    kind="curve",
)
def serving(km):
    good = 3 * km + 2 + 4
    bad = 3 + 2 * km + 4
    return (
        [good, bad],
        f"The predictions differ by {abs(good - bad)} min. A one-kilometer perturbation reveals slopes of 3 and 2 even when a single input produces a tie.",
    )
