"""Recompute the numerical quick checks from the examples, independently of the reader."""

import json
from math import ceil, exp, isclose, log, sqrt
from pathlib import Path
from statistics import mean, median, pstdev

course = json.loads(
    (Path(__file__).resolve().parents[1] / "docs/course.json").read_text()
)
worked = {
    lesson["id"]: lesson["chapter"]["worked"]
    for module in course
    for lesson in module["lessons"]
}
checked = set()


def check(slug, result):
    """The displayed keys use the precision requested in each question."""
    assert slug not in checked
    answer = float(worked[slug]["answer"])
    assert isclose(answer, result, rel_tol=1e-12, abs_tol=1e-12), (slug, answer, result)
    checked.add(slug)


# 01–04 · Foundations
check("shapes", mean([16, 19, 28]))
check("strides", 4 + 1 * 4 + 1 * 2)
check("broadcast", 5 * 6 * 8)
check("matmul", 3 * 1 + 2 * 3 + 2)
check("autograd", 2 * (4 * 3 - 10) * 4)
check("descent", -4 * (1 - 2 * 0.375) ** 2)
check("accumulate", mean([-4, -2, -2, -2, 5]))


def entropy_b(scores):
    pivot = max(scores)
    return log(sum(exp(v - pivot) for v in scores)) - (scores[1] - pivot)


logits = [102, 101, 100]
check("stability", entropy_b([v + 500 for v in logits]) - entropy_b(logits))
check("tables", len([500, 640, 800]) * 4)
train = [2, 6]
check("splits", (-2 - mean(train)) / pstdev(train))
check("batches", (9 - 2) + (8 - 3))
check("streams", len(range(2, 17, 4)))
check("regression", 2.5 * 0.4 + 3)
check("nonlinear", 1.4 - 2 * max(0, 1.4 - 1))
check("modes", 10 / (1 - 0.6))
check("checkpoints", (2 + 1) * 2)

# 05–08 · Applications
check("baseline", median([8, 9, 10, 11, 32, 12]))
check("trees", 4 * (0.075 + 0.1) / 0.2)
check("threshold", 1 * 12 + 1 * 2)
readings = [18, 19, 20, 21, 300]
check("anomalies", median(abs(x - median(readings)) for x in readings))
check("kernels", 3 * (-2 + 7))
check("digits", 7 * (4 * 6 * 6 + 1))
check("segment", 2 * 4 / (4 * 4))
check("transfer", 128 + 1)
check("spectrum", 8 / 64)
check("forecast", sum(target <= 5 for target in (4, 5, 6)))
check("recurrent", (1.75 + 6) / 2)
check("denoise", 4 * 16 / 4**2)
check("factors", sum(weight - 0.1 * (-2) for weight in (2, 1)))
check("cosine", (0.6 - 1) ** 2 + 0.8**2)
check("faiss_search", 5000 * 64 * 4)
check("ranking", sum([True, False, True, True]) / 4)

# 09–12 · Transformers, hardware, distributed training and experiments
check("tokens", 3 + 2)
check("attention", mean([10, 20]))
check("encoder", mean([1, 5]))
check("tiny_bert", (12 + 1) * 3)
check("devices", 32 * 3 * 64 * 64 * 4)
check("timing", 48 / 16)
check("precision", (2 / 128) / (1 / 128))
check("coreml", (20 + 3 * 100) - (80 + 100))
check("sampler", ceil(23 / 4) * 4 - 23)
check("shards", max(5 + 10, 2 + 2, 2 + 2, 2 + 2))
check("parallel", 0 - 0.04 * mean([-5, -25]))
check("metrics", round(2 * 10 / (2 * 10 + (8 - 4) + 4), 3))
check("sweep", mean([0.2 - 0.3, 0.15 - 0.12, 0.31 - 0.48, 0.29 - 0.25]))
check("plots", 5 * 3)
check("uncertainty", mean([1, -2, 1]))
check("serving", 2 * 3)

# 13–16 · Differentiation and language models
x = -2
check("scalar_graph", (2 * x**2 + 2) * (2 * x))
check("matrix_backward", (0 - 1) + (0 - (-3)))
check("check_gradient", ((2.02) ** 3 - (1.98) ** 3) / 0.04 - 12)
check("hand_mlp", 0 - 0.2 * (-0.5))
check("bigrams", round((1 / 3) * (1 / 3), 3))
check("smoothing", 2 / (4 + 3 * 2))
check("table_logits", 10 * 0.4 - 5)
check("context_mlp", max(2, 2) / 4)
check("byte_pairs", len("ananan".replace("an", "X")))
check("split_heads", 0.7 * (7 - 5))
check("tiny_gpt", 8 - 1)
check("decode", 4**2 / (4**2 + 2**2))
check("one_batch", sum(max(row) for row in [(2, 2), (0, 2), (1, 0)]))
check("init_depth", sqrt(2 / 128))
check("norm_axes", mean([1, 5 + 10]))
check("adam_decay", 0.05 * 0.4 * 15)

# 17–20 · Classical machine learning
check("iris_neighbors", ((5.4 - 5) / 2) ** 2 + ((2.1 - 2) / 0.2) ** 2)
check("perceptron", -1 * (1 * (-2) - 2))
check("margins", max(0, 1 - (2 * 0.8 - 1)))
check("kernel_map", (2 * 1 + 1 * (-2)) ** 2)
check("pca", (4 - 4) ** 2 + (3 - 0) ** 2)
check("lloyd", mean([2, 3, 10]))
check("gaussian_em", 0.75 / (0.75 + 0.25))
check("spectral", 0.25 * (1 - (-1)) ** 2)
check("cart", 0.5 - (4 / 6) * (1 - (3 / 4) ** 2 - (1 / 4) ** 2))
check("bagging", round((1 - 1 / 4) ** 4, 3))
check("adaboost", 0.04 * 2 / (0.8 * 0.5 + 0.2 * 2))
check("boosting", 5 + 0.2 * 3)
check("brier", 0.6 * (1 - 0.4) ** 2 + 0.4 * (0 - 0.4) ** 2)
check("calibration", 1 / (1 + exp(-log(16) / 2)))
check("prevalence", 0.95 * 0.01 * 20000)
check("conformal", ceil((39 + 1) * 0.9))

# 21–24 · Architectures
check("lenet", sum(w * v for w, v in zip((2, 0, -1), (0, 0, 1))))
check("residual", (1 - 0.25) ** 2)
check("gradcam", round(-1 / (3 * 4), 4))
check("patches", (4 + 1) ** 2)
check("through_time", 0.5**4)
check("lstm_cell", 0.75 * 2 + 0.5 * (-0.4))
# A deterministic decoder sees the same prefixes through the first error.
check("seq2seq", sum([True, True, False]))
check("alignment", mean([0, 4]))
check("skipgram", 2 / (2 + 6))
check("towers", 6 / (1 + 6 + 1))
check("pairwise", -1 - 2)
check("contrastive", round(1 / (2 * 5 - 1), 3))
check("gcn", sqrt(6) * 3 * 3 * sqrt(6))
check("equivariance", [4, 9, 12, 20][[2, 0, 3, 1][2]])
check("gat", mean([2, 10]))
check("node_labels", len([0, 3, 4, 7]) - 1)

# 25–28 · Modern methods
check("bandit", 100 * 0.2 * mean([0.7 - 0.4, 0.7 - 0.55, 0]))
check("bellman", 0.5 ** (5 - 1))
check("q_learning", 0.4 + 0.25 * (0.9 * 0.8 - 0.4))
check("replay", 0.2 + 0.9 * max(0.3, 0.8))
check("reparam", exp(log(4)))
check("vae", 100 * (330 + 120) / 500)
check("gan_loss", abs(0.2 - 1) / abs(-0.2))
check("adversary", (3**2 - (3 - 2) ** 2) / 2)
check("diffuse", sqrt(0.25) * 1.44)
check("posterior", 0.85 * 1 + 0.15 * (-1))
check("noise_net", sqrt(0.8 / (1 - 0.8)) * 0.15)
check("ddim", 1 * (-0.75) + sqrt(1 - 1**2) * 1.6)
check("distill", log(exp(8 / 3) / exp(2 / 3)))
check("lora", 4 * 256 + 128 * 4)
check("int8", 2.54 / 127 / 2)
check("kv_cache", (10 + 2 + 2 * 5 + 8) / (1 + 1 + 2 + 1))

assert checked == set(worked), set(worked) - checked
print(f"{len(checked)} numerical quick checks verified independently")
