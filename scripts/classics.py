"""Reading paths for the classic experiments. Each lab names its primary source."""

# title, introductory question, illustration filename, prerequisite lesson, modules
TRACKS = [
    (
        "From scratch",
        "Follow Andrej Karpathy’s teaching path from a single derivative to a language model. Build the machinery, test a claim and deliberately break a training run.",
        "language",
        "autograd",
        [
            (
                "Backprop by hand",
                "Trace a scalar graph, check matrix derivatives and teach a network XOR.",
                "scalar_graph matrix_backward check_gradient hand_mlp",
                "graph",
            ),
            (
                "Character models",
                "Count transitions and give a robot name generator a longer memory.",
                "bigrams smoothing table_logits context_mlp",
                "bigram",
            ),
            (
                "A pocket GPT",
                "Merge bytes, split attention heads and learn to recall a distant bit.",
                "byte_pairs split_heads tiny_gpt decode",
                "merges",
            ),
            (
                "Training diagnostics",
                "Find impossible batches, fading signals and subtle optimizer differences.",
                "one_batch init_depth norm_axes adam_decay",
                "activation",
            ),
        ],
    ),
    (
        "Classical ML",
        "Work from Fisher’s iris measurements to uncertainty sets. Compare the boundaries, assumptions and costs of competing models.",
        "geometry",
        "splits",
        [
            (
                "Decision boundaries",
                "Compare neighbors, perceptrons and support vectors on small datasets.",
                "iris_neighbors perceptron margins kernel_map",
                "margin",
            ),
            (
                "Unsupervised structure",
                "Compress, cluster and separate curved groups with a graph.",
                "pca lloyd gaussian_em spectral",
                "cluster",
            ),
            (
                "Trees & ensembles",
                "Grow a split, vote with trees and correct residuals step by step.",
                "cart bagging adaboost boosting",
                "tree",
            ),
            (
                "Reliable predictions",
                "Measure probability quality, calibrate scores and build intervals.",
                "brier calibration prevalence conformal",
                "calibrate",
            ),
        ],
    ),
]
