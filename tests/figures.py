"""Verify teaching figures against hand calculations and cross-setting invariants."""

import json
from math import exp, isclose, isfinite, log, sqrt, tanh
from pathlib import Path

course = json.loads(
    (Path(__file__).resolve().parents[1] / "docs/course.json").read_text()
)
models = {lab["id"]: lab["figure"] for m in course for lab in m["lessons"]}
checked = set()


def frame(slug, setting):
    model = models[slug]
    return model["frames"][model["inputs"].index(setting)][0]


def check(slug, setting, expected):
    values = frame(slug, setting)
    assert len(values) == len(expected), slug
    assert all(
        isclose(x, y, rel_tol=1e-6, abs_tol=1e-7) for x, y in zip(values, expected)
    ), (slug, setting, values, expected)
    checked.add(slug)


def probability(weights):
    return [v / sum(weights) for v in weights]


# Tensor operations, gradients, data and fitting
check("shapes", 28, [-5, -2, 7])
check("strides", 0, [0] * 4 + [1, 1, 0, 0] * 2)
check("broadcast", "[3, 1, 1]", [0] * 3 + [4] * 3 + [0] * 3)
check("matmul", 3, [13, 11])
check("autograd", 3, [4, 16])
check("descent", 1, [-4, 4] * 3)
check("accumulate", 5, [-1, 0])
check("stability", 101, probability([exp(2), exp(1), 1]))
check("tables", "Both", [1, 0, 1])
check("splits", 10, [-1, -sqrt(1.5)])
check("batches", "Extremes", [7, 5, 0, 0])
check("streams", 17, [5, 4, 4, 4])
check("regression", 2.5, [0.5])
check("nonlinear", 1.4, [1.4, 0.8, 0.6])
check("modes", 0.25, [8, 6])
check("checkpoints", 20, [38, 3])

# Applied models
check("baseline", 32, [14, 10])
check("trees", 0.075, [4, 3.5, 0.5])
check("threshold", 0.45, [2, 0, 2])
check("anomalies", 30, [sqrt(18.64), 1])
check("kernels", 7, [0, 5, 5, 0])
check("digits", 7, [40, 1015, 1055])
check("segment", 1, [1, 2, 2, -1, 0, 0] * 2)
check("transfer", 6, [3096 / 1024, 3])
check("spectrum", 1.5, [0, 0, 0, 1, 0, 0, 0, 0, 0])
check("forecast", 5, [1, 1, 1, 1, 1, 0] + [0] * 6)
check("recurrent", "Input 3", [2, 5, 1, 0.5])
check("denoise", -1, [16, 0])
check("factors", 2, [3, 4, -1])
check("cosine", 10, [30, 12.5, -25])
check("faiss_search", 90, [1, 0.6, 0, 0])
check("ranking", 4, [0.75, 1])

# Attention, devices, distribution and measurement
check("tokens", "now", [-1, 3, 0, 3, -1, 5, 0, 5])
check("attention", 0, [1 / 3] * 3)
check("encoder", 1, [1, 2, 3])
check("tiny_bert", 1, [0.5, 0.5])
check("devices", 32, [0.5, 1.5, 0.75])
check("timing", 2, [0.4, 10, 6.2])
check("precision", 10, [1, 8])
check("coreml", 30, [110, 110])
check("sampler", 3, [1, 2, 1, 1, 1, 2, 1])
check("shards", "File 5", [12 + 2, 2 + 10, 4, 4])
check("parallel", 1, [0.3, 0.02 * 35 / 3])
check("metrics", 4, [(1 + 16 / 24) / 2, 20 / 28])
check("sweep", 0.29, [-0.10, 0.03, -0.17, 0.04, -0.05])
check("plots", 30, [0.11, 0.12])
check("uncertainty", 14, [1, 1, 1, 1])
check("serving", 8, [30, 23])

# From scratch
check("scalar_graph", -2, [-4, -20, -16, -40])
check("matrix_backward", -3, [-1, 3, 2, 5])
check("check_gradient", 0.01, [4, 4])
check("hand_mlp", 0, [0.5, 0.5])
check("bigrams", "n", [1 / 3, 2 / 3, 0])
check("smoothing", 2, [0.5, 0.3, 0.2])
check("table_logits", 5, [0] * 3)
check("context_mlp", 2, [0.5, 1])
check("byte_pairs", 3, [5, 1] + [0] * 4)
check("split_heads", 5, [4, 4.5, 8.5, -0.5])
check("tiny_gpt", 4, [3 * log(2) / 4, 0])
check("decode", 0.5, probability([16, 4, 1]))
check("one_batch", 2, [5, 2])
check("init_depth", 4, [1 / 16, 1])
check("norm_axes", -4, [1, 2, 0, -1 / sqrt(1.00001)])
check("adam_decay", 15, [0.05, 0.3])


# Classical machine learning
check("iris_neighbors", 0.2, [0.09, 1, 1.25])
check("perceptron", 2, [4, 1, 1])
check("margins", 0.8, [0.6, 0.4])
check("kernel_map", -1, [9, -12, 4, 1])
check("pca", 90, [2, 18])
check("lloyd", "Reassign", [0, 4, 9, 2.75**2, 4.75**2])
check("gaussian_em", 0.3, [0.5, 0.5])
check("spectral", 0, [0, 0, 8])
check("cart", 4.5, [0.25, 0, 0.25])
check("bagging", 4, [2, 1, 2, 0])
check("adaboost", 2, [0.4, 0.4, 0.8])
check("boosting", 1, [1, 10])
check("brier", 0.4, [0.216, 0.064, 0.28])
check("calibration", 2, [0.25, 2 / 3, 0.75])
check("prevalence", 1, [190, 198])
check("conformal", 95, [10, 9])

# Architectures
check("lenet", 4, [0, 0, 1])
check("residual", -1, [1, 0])
check("gradcam", "After ReLU", [1, 0, 0, 1])
check("patches", "Bottom right", [0] * 10 + [1, 1, 0, 0, 1, 1])
check("through_time", 1, [0.002, tanh(0.002)])
check("lstm_cell", 3, [1.2, tanh(1.2)])
check("seq2seq", 3, [-1, 1, 1, -1, -1, -1])
check("alignment", 0, [0.5, 3, 92 / 5, 102 / 5])
check("skipgram", 3, [0])
check("towers", 2, [log(10 / 6), log(10 / 8)])
check("pairwise", 0, [-0.5, 0.5])
check("contrastive", 0.5, probability([0, exp(1.6), exp(0.4), exp(0.4)]))
check("gcn", 1, [0.5, 1 / sqrt(6), 0, 0])
check("equivariance", "CAB", [13 - 16, 18 - 7, 7 - 18])
check("gat", "Local", [1, 0, 5])
check("node_labels", 2, [1] * 5 + [0] * 3)

# Modern methods
check("bandit", 0.2, [27, 15, 3])
check("bellman", 4, [0.729, 0.81, 0.9, 0.81, 0, 1, 0.9, 1, 0])
check("q_learning", 2, [0, 0, 0.081, 0.51])
check("replay", -2, [1.5, -1])
check("reparam", 1, [1.4, 1])
check("vae", 0.1, [0.6562, 0.3438])
check("gan_loss", 0, [0.5, 0.5])
check("adversary", 2, [0.5] * 3)
check("diffuse", 0.25, [1, 0.75])
check("posterior", 0, [0, 0])
check("noise_net", 0.9, [0.1, 0.3])
check("ddim", 1, [0.10066796, 0.66560810])
check("distill", 3, probability([exp(7 / 3), exp(1), 1]))
check("lora", 2, [56, 192])
check("int8", 127, [0.128, 0, 0.128])
check("kv_cache", 3, [1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0])

assert checked == set(models), set(models) - checked
assert len(set(m["title"] for m in models.values())) == len(models)

count = 0
for slug, m in models.items():
    assert len(m["frames"]) == len(m["inputs"])
    for setting, (values, caption) in zip(m["inputs"], m["frames"]):
        count += 1
        assert all(isfinite(n) for n in values) and caption, slug
        if slug in {
            "stability",
            "attention",
            "tiny_bert",
            "bigrams",
            "smoothing",
            "decode",
            "gaussian_em",
            "contrastive",
            "vae",
            "gan_loss",
        }:
            assert all(0 <= n <= 1 for n in values) and isclose(
                sum(values), 1, abs_tol=1e-8
            ), slug
        if slug in {"table_logits", "pairwise", "shapes"}:
            assert isclose(sum(values), 0, abs_tol=1e-8), slug
        if slug == "posterior":
            assert isclose(0.8 * values[0] + 0.6 * values[1], setting, abs_tol=1e-8)
        if slug == "kv_cache":
            assert [sum(values[:6]), sum(values[6:])] == [setting + 1, setting + 2]
        if slug == "pca":
            assert isclose(sum(values), 20)
        if slug == "byte_pairs":
            assert sum(values) == 6
        if slug == "node_labels":
            assert sum(values) == [1, 4, 5, 8][setting]
        if slug == "shards":
            assert sum(values) == 34
        if slug == "cart":
            assert isclose(sum(values), 0.5, abs_tol=1e-8)
        if slug == "kernel_map":
            assert isclose(sum(values[:3]), values[-1])
print(
    f"{len(checked)} figures compared with worked calculations, {count} settings checked"
)
