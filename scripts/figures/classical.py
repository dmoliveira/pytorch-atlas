"""Geometry, unsupervised methods, trees and reliability."""

from math import ceil, cos, exp, log, radians, sin

from . import figure


@figure(
    "Change the nearest specimen",
    "Scale of feature two (cm)",
    [0.1, 0.15, 0.2, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 1, 1.5, 2],
    0.2,
    "Squared distance to [5, 2]",
    ["A · class 0", "B · class 1", "C · class 1"],
    "Keep the first scale at 2 cm and divide each difference in the second coordinate by the slider value. At what scale does the closest class change?",
)
def iris_neighbors(scale):
    d = [0.6**2 / 4, 0.2**2 / scale**2, 1 / 4 + 0.2**2 / scale**2]
    winner = "ABC"[d.index(min(d))]
    return (
        d,
        f"{winner} is closest. A and B would tie at a second-feature scale of two thirds of a centimeter.",
    )


@figure(
    "Replay each perceptron mistake",
    "Examples seen",
    range(4),
    1,
    "Signed score of each training example",
    ["−2, negative", "1, negative", "3, positive"],
    "Start from zero, including the intercept. Advance through the three examples. Which point becomes misclassified when the first update is made?",
)
def perceptron(t):
    data = [(-2, -1), (1, -1), (3, 1)]
    w = b = 0
    for x, y in data[:t]:
        if y * (w * x + b) <= 0:
            w += x * y
            b += y
    scores = [y * (w * x + b) for x, y in data]
    return (
        scores,
        f"Weights are [{w}, {b}]. Positive signed scores occur on {sum(s > 0 for s in scores)} of three examples. A zero also triggers an update.",
    )


@figure(
    "Cross the boundary before clearing the margin",
    "First coordinate",
    [x / 10 for x in range(-5, 16)],
    0.8,
    "Scores for a positive example",
    ["Signed score", "Hinge loss"],
    "Move the example across the line at 0.5. Locate the region where it is correctly classified yet still contributes to hinge loss.",
    kind="curve",
)
def margins(x):
    score = 2 * x - 1
    return (
        [score, max(0, 1 - score)],
        f"Signed distance is {score / 2:.2f}. The positive margin is satisfied at coordinates of one and above.",
    )


@figure(
    "Cancel two lifted coordinates",
    "Second coordinate of z",
    [x / 2 for x in range(-8, 5)],
    -1,
    "Contributions to the quadratic kernel",
    ["First square", "Cross term", "Second square", "Kernel sum"],
    "Fix x = [1, 2] and start z at [3, −1]. The cross term can be negative. Can the sum be negative for this kernel?",
)
def kernel_map(y):
    parts = [9, 12 * y, 4 * y * y]
    return (
        parts + [sum(parts)],
        f"The original dot product is {3 + 2 * y:g}. Its square is {(3 + 2 * y) ** 2:g}, even when the mixed term is negative.",
    )


@figure(
    "Rotate a one-dimensional reconstruction",
    "Axis angle (degrees)",
    range(0, 181, 10),
    0,
    "Total squared length",
    ["Retained", "Discarded"],
    "Project the four centered observations onto a line through the origin. Compare a horizontal line, a vertical line and a horizontal line with its sign reversed.",
    kind="curve",
)
def pca(angle):
    t = radians(angle)
    retained = 18 * cos(t) ** 2 + 2 * sin(t) ** 2
    return (
        [retained, 20 - retained],
        f"The projection preserves {retained / 20:.1%} of the original squared length. Reversing a direction changes coordinates but preserves the reconstructed points.",
    )


@figure(
    "Alternate assignment and movement",
    "Half-step",
    ["Assign once", "Move once", "Reassign", "Move again"],
    "Assign once",
    "Squared distance paid by each address",
    ["0", "2", "3", "9", "11"],
    "Start depots at 0 and 3. When the depots move, hold assignments fixed until the next assignment step. Watch the costs of addresses 2 and 3.",
)
def lloyd(stage):
    points = [0, 2, 3, 9, 11]
    groups = 1 if stage in {"Assign once", "Move once"} else 3
    a, b = {
        "Assign once": (0, 3),
        "Move once": (0, 6.25),
        "Reassign": (0, 6.25),
        "Move again": (5 / 3, 10),
    }[stage]
    costs = [(point - (a if j < groups else b)) ** 2 for j, point in enumerate(points)]
    return (
        costs,
        f"Depots at {a:.4g} and {b:.4g}. The first serves {groups} of five addresses. Total cost is {sum(costs):.5g}.",
    )


@figure(
    "Balance prior mass and local evidence",
    "Density under B",
    [i / 20 for i in range(1, 21)],
    0.6,
    "Posterior membership probability",
    ["Component A", "Component B"],
    "Fix the mixture weights at 0.75 and 0.25 and A’s density at 0.1. How much larger must B’s density be to compensate for its smaller prior?",
    kind="curve",
)
def gaussian_em(density):
    a = 0.75 * 0.1
    b = 0.25 * density
    return (
        [a / (a + b), b / (a + b)],
        f"Unnormalized weights are {a:.4g} and {b:.4g}. At density 0.3 for B, both components share responsibility equally.",
    )


@figure(
    "Price a cut through a bridge",
    "Bridge weight",
    [i / 10 for i in range(21)],
    0.5,
    "Graph signal energy",
    ["Constant", "Two groups", "Alternating"],
    "Give the two internal edges weight one and add a bridge from node 1 to node 2. Compare [1, 1, −1, −1] with a sign change at every edge.",
    kind="curve",
)
def spectral(w):
    return (
        [0, 4 * w, 8 + 4 * w],
        f"The bridge adds {4 * w:g} units to either nonconstant signal. The alternating signal also pays four on each internal edge.",
    )


@figure(
    "Move the first split",
    "Width threshold",
    [1.5, 2.5, 3.5, 4.5, 5.5],
    2.5,
    "Gini impurity and gain",
    ["Left weighted", "Right weighted", "Gain"],
    "Slide the cut through labels 0, 0, 1, 0, 1, 1. Each child pays its fraction of the data times its impurity. Find the two equally good cuts.",
)
def cart(threshold):
    labels = [0, 0, 1, 0, 1, 1]
    cut = int(threshold)

    def weighted(rows):
        p = sum(rows) / len(rows)
        return len(rows) / len(labels) * 2 * p * (1 - p)

    a, b = weighted(labels[:cut]), weighted(labels[cut:])
    return (
        [a, b, 0.5 - a - b],
        f"Child sizes are {cut} and {6 - cut}. The three bars sum to the parent impurity 0.5. This split removes {(0.5 - a - b) / 0.5:.1%} of that impurity.",
    )


@figure(
    "Count out-of-bag votes",
    "Trees included",
    range(1, 5),
    1,
    "Eligible tree count by original row",
    ["Row 0", "Row 1", "Row 2", "Row 3"],
    "Add the trees in table order. A tree may vote for a row only when its bootstrap sample left that row out. Does every new tree increase coverage?",
)
def bagging(n):
    draws = [[0, 0, 1, 3], [1, 1, 3, 3], [2, 2, 2, 3], [0, 1, 2, 3]][:n]
    votes = [sum(i not in draw for draw in draws) for i in range(4)]
    return (
        votes,
        f"With {n} trees there are {sum(votes)} eligible votes covering {sum(v > 0 for v in votes)} of four rows. An empty vote count means no prediction.",
    )


@figure(
    "Choose a vote for the weak learner",
    "Multiplier for errors",
    [1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 3, 3.5, 4],
    2,
    "Exponential weight mass",
    ["Correct", "Incorrect", "Normalizer"],
    "The learner misses 20 percent of the original mass. Multiply mistakes by the selected factor and divide the correct group by it. Find the minimum normalizer.",
    kind="curve",
)
def adaboost(factor):
    good = 0.8 / factor
    bad = 0.2 * factor
    return (
        [good, bad, good + bad],
        f"Vote α = log({factor}) = {log(factor):.4f}. After normalization, mistakes hold {bad / (good + bad):.1%} of the mass.",
    )


@figure(
    "Overshoot the residual target",
    "Step multiplier",
    [n / 10 for n in range(21)],
    0.5,
    "Squared error averaged over four observations",
    ["After one tree", "Starting error"],
    "Fit the fixed correction [−3, −3, 3, 3] to targets [1, 3, 7, 9] from a prediction of five. Explore multipliers beyond one.",
    kind="curve",
)
def boosting(rate):
    predictions = [5 - 3 * rate] * 2 + [5 + 3 * rate] * 2
    mse = sum((a - b) ** 2 for a, b in zip(predictions, [1, 3, 7, 9])) / 4
    return (
        [mse, 10],
        f"The left leaf predicts {predictions[0]:g}, the right {predictions[-1]:g}. Even the best multiplier here leaves variation within each leaf.",
    )


@figure(
    "Price an overconfident forecast",
    "Reported rain probability",
    [i / 20 for i in range(21)],
    0.6,
    "Expected squared error",
    ["Rain term", "Dry term", "Brier score"],
    "Rain occurs 60 percent of the time. Increasing the forecast helps on rainy days and hurts on dry ones. Find the probability that minimizes the total.",
    kind="curve",
)
def brier(p):
    wet = 0.6 * (1 - p) ** 2
    dry = 0.4 * p * p
    return (
        [wet, dry, wet + dry],
        f"The avoidable loss is ({p:g} − 0.6)² = {(p - 0.6) ** 2:.4f}. The remaining 0.24 is present even with the correct probability.",
    )


@figure(
    "Soften reliable and unreliable scores alike",
    "Temperature",
    [i / 4 for i in range(2, 17)],
    1,
    "Predicted probability",
    ["Odds 1 to 9", "Odds 4 to 1", "Odds 9 to 1"],
    "Keep three logits fixed and apply the same temperature to all. Watch the ranking and the distance of each probability from one half.",
    kind="curve",
)
def calibration(temp):
    probs = [1 / (1 + exp(-log(odds) / temp)) for odds in (1 / 9, 4, 9)]
    return (
        probs,
        f"The largest probability is {max(probs):.3f}. Two examples are still above 0.5. Choosing the temperature requires separate labeled calibration data.",
    )


@figure(
    "Change the base rate of defects",
    "Defective parts (%)",
    [0.1, 0.25, 0.5, 1, 2, 3, 4, 5, 7.5, 10],
    2,
    "Expected alerts out of 20,000 parts",
    ["True alerts", "False alerts"],
    "Keep sensitivity at 95 percent and the false positive rate at one percent. Reduce prevalence until false alarms are the majority.",
)
def prevalence(rate):
    bad = 20000 * rate / 100
    tp = 0.95 * bad
    fp = 0.01 * (20000 - bad)
    return (
        [tp, fp],
        f"Expected precision is {tp / (tp + fp):.2%}. The detector settings stay fixed while the mix of incoming cases changes.",
    )


@figure(
    "Run out of calibration ranks",
    "Target coverage (%)",
    range(50, 100, 5),
    80,
    "Required rank versus available calibration errors",
    ["Required rank", "Available errors"],
    "Start from nine ordered errors. Move the target above 90 percent and inspect the interval for a prediction of 30 minutes.",
)
def conformal(percent):
    errors = [1, 1.5, 2, 2.5, 3, 3.5, 4, 6, 9]
    rank = ceil((len(errors) + 1) * percent / 100)
    if rank > len(errors):
        return (
            [rank, len(errors)],
            "Rank ten has no observed error. This finite-sample rule uses an unbounded interval here.",
        )
    radius = errors[rank - 1]
    return (
        [rank, len(errors)],
        f"Error at rank {rank} is {radius:g}. The interval runs from {30 - radius:g} to {30 + radius:g} minutes.",
    )
