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
    (
        "Architectures",
        "Revisit the ideas behind image recognition, sequence translation, recommendations and graph networks. Test what each architecture preserves or forgets.",
        "vision",
        "nonlinear",
        [
            (
                "From LeNet to ViT",
                "Classify digits, trace skip paths, localize evidence and tokenize images.",
                "lenet residual gradcam patches",
                "patches",
            ),
            (
                "Memory & alignment",
                "Follow recurrent gradients, open an LSTM cell and align two sequences.",
                "through_time lstm_cell seq2seq alignment",
                "memorygate",
            ),
            (
                "Learning embeddings",
                "Train with negative examples, pairwise ranks and contrastive views.",
                "skipgram towers pairwise contrastive",
                "contrast",
            ),
            (
                "Graph networks",
                "Mix neighboring features, permute labels and learn where to attend.",
                "gcn equivariance gat node_labels",
                "neighbors",
            ),
        ],
    ),
    (
        "Modern methods",
        "Explore decision-making and generative modeling in tiny worlds. Then make inference cheaper and check which results survive.",
        "frontier",
        "attention",
        [
            (
                "Reinforcement learning",
                "Explore a bandit and teach two agents to find a reward.",
                "bandit bellman q_learning replay",
                "bellman",
            ),
            (
                "Latent generators",
                "Differentiate through samples and train miniature VAEs and GANs.",
                "reparam vae gan_loss adversary",
                "latent",
            ),
            (
                "Diffusion models",
                "Corrupt a signal, learn its noise and generate points in reverse.",
                "diffuse posterior noise_net ddim",
                "diffusion",
            ),
            (
                "Efficient inference",
                "Distill, adapt, quantize and cache a decoder’s keys and values.",
                "distill lora int8 kv_cache",
                "lowrank",
            ),
        ],
    ),
]
