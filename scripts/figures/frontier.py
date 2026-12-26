"""Reinforcement learning, generators, diffusion models and inference."""

from math import exp, sqrt, tanh

from . import figure


@figure(
    "Pay for exploration",
    "Random choice probability",
    [i / 20 for i in range(21)],
    0.2,
    "Expected pseudo-regret over 100 decisions",
    ["Greedy favors A", "Greedy favors B", "Greedy favors C"],
    "Freeze the ranking throughout the experiment. The best arm succeeds 70 percent of the time. Does increasing exploration always cost reward?",
    kind="curve",
)
def bandit(epsilon):
    random_cost = epsilon * 0.15 * 100
    costs = [random_cost + 100 * (1 - epsilon) * gap for gap in (0.3, 0.15, 0)]
    return (
        costs,
        f"Uniform choices contribute {random_cost:.2f} expected regret in every case. Randomizing helps a policy stuck on A but costs a policy already choosing C.",
    )


@figure(
    "Watch the exit inform the grid",
    "Synchronous sweeps",
    range(6),
    2,
    "Value at each grid location",
    3,
    "The center is a wall. The bottom right is the terminal exit. Both stay at zero. Apply one Bellman sweep at a time to the remaining seven cells.",
    kind="grid",
)
def bellman(steps):
    neighbors = {
        0: [1, 3],
        1: [0, 2],
        2: [1, 5],
        3: [0, 6],
        5: [2, 8],
        6: [3, 7],
        7: [6, 8],
    }
    values = [0.0] * 9
    for _ in range(steps):
        previous = values.copy()
        for i, candidates in neighbors.items():
            values[i] = max((1 if j == 8 else 0.9 * previous[j]) for j in candidates)
    return (
        values,
        f"{sum(v > 0 for v in values)} of seven navigable nonterminal states have positive value. The top-left value is {values[0]:.3f}.",
    )


@figure(
    "Walk right again",
    "Complete trips",
    range(0, 31),
    2,
    "Estimated value of moving right",
    ["Square 0", "Square 1", "Square 2", "Square 3"],
    "Always traverse the corridor from zero to four. Each visit moves the estimate 30 percent toward its target. Track the first trip that changes square zero.",
)
def q_learning(trips):
    q = [0.0] * 4
    for _ in range(trips):
        for s in range(4):
            target = 1 if s == 3 else 0.9 * q[s + 1]
            q[s] += 0.3 * (target - q[s])
    return (
        q,
        f"After {trips} trips, the first estimate is {q[0]:.4f}. Its long-run target is 0.729. The walker visits early squares before seeing each new reward.",
    )


@figure(
    "Compare the loss with its gradient",
    "Prediction minus target",
    [i / 4 for i in range(-12, 13)],
    1,
    "One transition before batch averaging",
    ["Smooth L1", "Derivative"],
    "Push the prediction far from a frozen target. Locate the points where the loss changes from quadratic to linear and the gradient stops growing.",
    kind="curve",
)
def replay(error):
    loss = 0.5 * error**2 if abs(error) < 1 else abs(error) - 0.5
    grad = max(-1, min(1, error))
    return (
        [loss, grad],
        f"With residual {error:g}, the derivative is {grad:g}. For a mean over 24 replay samples this row would contribute {grad / 24:.4f} to its selected score gradient.",
    )


@figure(
    "Pair every draw with its reflection",
    "Absolute noise magnitude",
    [i / 10 for i in range(21)],
    1,
    "Derivative of the paired squared cost",
    ["Mean parameter", "Log variance"],
    "Set the mean to 0.7 and the standard deviation to one. Average the derivative for a noise value and its negative. Which estimate is exact for every magnitude?",
    kind="curve",
)
def reparam(magnitude):
    zs = [0.7 - magnitude, 0.7 + magnitude]
    dm = sum(zs)
    dv = magnitude * (zs[1] - zs[0]) / 2
    return (
        [dm, dv],
        f"The draws give {zs[0]:.2f} and {zs[1]:.2f}. Odd noise terms cancel. The even term is {dv:.3f} compared with its population value of one.",
    )


@figure(
    "Corrupt a shared pattern",
    "Bit flip probability",
    [i / 40 for i in range(21)],
    0.1,
    "Mass across the 16 possible strings",
    ["Valid", "Invalid"],
    "Choose one of the two valid modes uniformly. Each of the four bits then flips independently. Find the setting that loses every trace of dependence.",
    kind="curve",
)
def vae(prob):
    copied = (1 - prob) ** 4
    inverted = prob**4
    valid = copied + inverted
    return (
        [valid, 1 - valid],
        f"Exact copies contribute {copied:.2%} and full inversions {inverted:.2%}. Each bit still has marginal probability one half.",
    )


@figure(
    "Rescue a vanishing generator signal",
    "Discriminator logit",
    range(-10, 11),
    -3,
    "Magnitude of the score derivative",
    ["Minimax", "Non-saturating"],
    "A large negative logit means confident rejection. Compare the slopes there, at zero and after the discriminator starts accepting the sample.",
    kind="curve",
)
def gan_loss(score):
    probability = 1 / (1 + exp(-score))
    return (
        [probability, 1 - probability],
        f"The two signed derivatives are {-probability:.5f} and {probability - 1:.5f}. The discriminator’s own input gradient still multiplies either signal.",
    )


@figure(
    "Move the generator past the data",
    "Generated mean",
    [i / 4 for i in range(17)],
    0,
    "Ideal real-data probability by observation",
    ["x = 0", "x = 2", "x = 4"],
    "Both populations have standard deviation one. Follow the equal-prior Gaussian classifier as the generator approaches the real mean of two and moves beyond it.",
    kind="curve",
)
def adversary(shift):
    def p(x):
        logit = ((x - shift) ** 2 - (x - 2) ** 2) / 2
        return 1 / (1 + exp(-logit))

    if shift == 2:
        note = "The two populations coincide. Every observation receives probability one half."
    else:
        note = f"The populations are equally likely at x = {(shift + 2) / 2:g}. Values {'above' if shift < 2 else 'below'} that point favor real measurements."
    return [p(x) for x in (0, 2, 4)], note


@figure(
    "Trade retained signal for Gaussian noise",
    "Cumulative retention",
    [i / 20 for i in range(21)],
    0.25,
    "Conditional moments at a clean value of two",
    ["Mean", "Variance"],
    "Start at the right with full signal and slide toward zero. Compare the square-root decay of the mean with the linear change in variance.",
    kind="curve",
)
def diffuse(bar):
    return (
        [2 * sqrt(bar), 1 - bar],
        f"The signal coefficient is {sqrt(bar):.4f} and the noise standard deviation is {sqrt(1 - bar):.4f}. Their squared coefficients sum to one.",
    )


@figure(
    "Ask the denoiser about an ambiguous reading",
    "Observed y",
    [i / 8 for i in range(-12, 13)],
    0.25,
    "Conditional estimates",
    ["Clean signal", "Noise"],
    "Use the two equally likely clean signs with signal amplitude 0.8 and noise scale 0.6. Move the observation just above zero. Why is the inferred noise negative?",
    kind="curve",
)
def posterior(y):
    clean = tanh(0.8 * y / 0.36)
    noise = (y - 0.8 * clean) / 0.6
    return (
        [clean, noise],
        f"P(positive) is {(clean + 1) / 2:.3f}. The reconstruction 0.8 × {clean:.3f} + 0.6 × {noise:.3f} gives {y:g} before rounding.",
    )


@figure(
    "Amplify a small prediction error",
    "Noise fraction",
    [i / 20 for i in range(1, 20)],
    0.9,
    "Absolute prediction error",
    ["Noise", "Clean signal"],
    "Force the noise predictor to make a constant error of 0.1. Check the clean estimate when the retained signal is weak.",
    kind="curve",
)
def noise_net(t):
    multiplier = sqrt(t / (1 - t))
    return (
        [0.1, 0.1 * multiplier],
        f"The clean reconstruction multiplies absolute error by {multiplier:.3f}. Squared error is multiplied by {multiplier**2:.3f}.",
    )


@figure(
    "Take two steps back to clean data",
    "Starting value",
    [i / 4 for i in range(-8, 9)],
    1,
    "Clean estimate after deterministic sampling",
    ["One jump", "Two jumps"],
    "Start at amplitude 0.1. Compare one jump to the end with a stop at 0.6. Inspect what happens if the starting sign flips or the input is exactly zero.",
    kind="curve",
)
def ddim(x):
    first = tanh(0.1 * x / 0.99)
    eps = (x - 0.1 * first) / sqrt(0.99)
    middle = 0.6 * first + 0.8 * eps
    second = tanh(0.6 * middle / 0.64)
    return (
        [first, second],
        f"The intermediate noisy point is {middle:.4f}. After two jumps the distance to the nearest valid sign is {1 - abs(second):.4f}.",
    )


@figure(
    "Reveal a teacher’s second choice",
    "Temperature",
    [i / 2 for i in range(1, 17)],
    3,
    "Soft target probabilities",
    ["Fox", "Dog", "Truck"],
    "Keep the teacher logits at 7, 3 and 0. How does the ratio of the two losing probabilities compare with their absolute values?",
    kind="curve",
)
def distill(t):
    weights = [exp(s / t) for s in (0, -4, -7)]
    p = [w / sum(weights) for w in weights]
    return (
        p,
        f"The winner stays the same. Dog is {p[1] / p[2]:.3g} times as likely as truck. The hard target alone would discard this ratio.",
    )


@figure(
    "Find the adapter break-even rank",
    "Adapter rank",
    range(1, 13),
    2,
    "Trainable scalar weights",
    ["Adapter", "Full change"],
    "A 16-input, 12-output projection keeps its base frozen. Count both factors as you increase rank. At what point would a dense update use fewer parameters?",
    kind="curve",
)
def lora(rank):
    costs = rank * (16 + 12)
    dense = 16 * 12
    return (
        [costs, dense],
        f"The adapter uses {costs / dense:.1%} of the dense update’s parameter count. The original {dense} base weights still occupy storage.",
    )


@figure(
    "Let an outlier set the scale",
    "Maximum in the other row",
    [0.254, 1.27, 2.54, 6.35, 12.7, 25.4, 38.1, 50.8, 63.5, 127],
    127,
    "Output for input [1, 1]",
    ["Original", "Global scale", "Per row"],
    "Keep the small row at [0.254, −0.126]. Increase the largest magnitude elsewhere. Rounding can change the sign balance before it removes both codes.",
)
def int8(maximum):
    scale = maximum / 127
    codes = [round(w / scale) for w in (0.254, -0.126)]
    return (
        [0.128, sum(codes) * scale, 0.128],
        f"Global step {scale:.4g} gives codes {codes}. The separate small-row step is always 0.002, with codes [127, −63].",
    )


@figure(
    "Append queries to an existing cache",
    "Already cached positions",
    range(5),
    3,
    "Two new queries × six key slots",
    6,
    "A one permits attention. Unused slots and future keys stay at zero. Move the prefix length and compare the two new mask rows with an upper-left triangle.",
    kind="grid",
)
def kv_cache(prefix):
    mask = [int(j <= prefix + i) for i in range(2) for j in range(6)]
    return (
        mask,
        f"The two queries can see {prefix + 1} and {prefix + 2} keys. Storing {prefix + 2} positions for one batch, two heads, width four and float32 costs {(prefix + 2) * 2 * 2 * 4 * 4} bytes for keys and values.",
    )
