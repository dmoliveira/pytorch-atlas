# Classic experiments · Reading guide

Start with a question. Before looking at the code, sketch the predicted result and name a condition that could change it. Follow a lab link for the executable version and its worked explanation. Then compare the small model with the original work.

Each entry pairs an independently written experiment with a primary paper, an educator’s project or technical documentation. Cite the original work in your reports. Match its assumptions and evaluation protocol before comparing scores.

[Open the course](https://dmoliveira.github.io/pytorch-atlas/) · [Four-year project plan](PROJECTS.md) · [Download and run the labs](README.md#-run-your-first-lab)

## From scratch

[<img alt="From scratch study path" src="docs/assets/editions/language.webp" width="480">](https://dmoliveira.github.io/pytorch-atlas/#classics/language)

Follow Andrej Karpathy’s teaching path from a single derivative to a language model. Build the machinery, test a claim and deliberately break a training run.

[Review the prerequisite](https://dmoliveira.github.io/pytorch-atlas/#lesson/autograd) · [Open this path](https://dmoliveira.github.io/pytorch-atlas/#classics/language)

### 13 · Backprop by hand

Trace a scalar graph, check matrix derivatives and teach a network XOR.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/graph) · [Open notebook](docs/notebooks/13.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [A backward engine in plain Python](https://dmoliveira.github.io/pytorch-atlas/#lesson/scalar_graph) · [Python](docs/labs/scalar_graph.py) | At x = 3, write the three contributions to the input gradient before running the program. | [Andrej Karpathy · micrograd](https://github.com/karpathy/micrograd) |
| [Derive a minibatch backward pass](https://dmoliveira.github.io/pytorch-atlas/#lesson/matrix_backward) · [Python](docs/labs/matrix_backward.py) | Three rows each produce two outputs. Should the derivative of the mean squared error divide by three or six? | [Rumelhart, Hinton & Williams · Learning representations by back-propagating errors (1986)](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf) |
| [Catch a missing factor with a gradient check](https://dmoliveira.github.io/pytorch-atlas/#lesson/check_gradient) · [Python](docs/labs/check_gradient.py) | Which candidate should agree with the numerical slope at a step of 0.0001? | [Stanford CS231n · Gradient checks](https://cs231n.github.io/neural-networks-3/) |
| [Train XOR without autograd](https://dmoliveira.github.io/pytorch-atlas/#lesson/hand_mlp) · [Python](docs/labs/hand_mlp.py) | If tanh becomes the identity, can the two affine layers still represent XOR? | [Andrej Karpathy · Neural Networks Zero to Hero](https://karpathy.ai/zero-to-hero.html) |

### 14 · Character models

Count transitions and give a robot name generator a longer memory.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/bigram) · [Open notebook](docs/notebooks/14.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [A name generator you can audit](https://dmoliveira.github.io/pytorch-atlas/#lesson/bigrams) · [Python](docs/labs/bigrams.py) | From the names below, list all the ways to leave the letter r and predict their probabilities. | [Andrej Karpathy · makemore](https://github.com/karpathy/makemore) |
| [What does an unseen pair cost?](https://dmoliveira.github.io/pytorch-atlas/#lesson/smoothing) · [Python](docs/labs/smoothing.py) | The sequence ro appears in training. Does that guarantee a finite score for the held-out name riva? | [Jurafsky & Martin · N-gram Language Models](https://web.stanford.edu/~jurafsky/slp3/3.pdf) |
| [Turn a count table into a neural layer](https://dmoliveira.github.io/pytorch-atlas/#lesson/table_logits) · [Python](docs/labs/table_logits.py) | If every logit in one row increases by 30, which probabilities move? | [Andrej Karpathy · makemore, bigram models](https://github.com/karpathy/makemore) |
| [Make a neural language model remember](https://dmoliveira.github.io/pytorch-atlas/#lesson/context_mlp) · [Python](docs/labs/context_mlp.py) | For training names mira, miro, niva and nivo, what is the best possible accuracy at that ambiguous step given only i? | [Bengio et al. · A Neural Probabilistic Language Model (2003)](https://www.jmlr.org/papers/v3/bengio03a.html) |

### 15 · A pocket GPT

Merge bytes, split attention heads and learn to recall a distant bit.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/merges) · [Open notebook](docs/notebooks/15.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [Build a reversible byte-pair tokenizer](https://dmoliveira.github.io/pytorch-atlas/#lesson/byte_pairs) · [Python](docs/labs/byte_pairs.py) | Can this vocabulary round-trip an unseen orange emoji without learning a special token for it? | [Andrej Karpathy · minbpe](https://github.com/karpathy/minbpe) |
| [Split, mask and reunite attention heads](https://dmoliveira.github.io/pytorch-atlas/#lesson/split_heads) · [Python](docs/labs/split_heads.py) | With embedding width 12 and three heads, what number divides each head's raw scores? | [Vaswani et al. · Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) |
| [Train a pocket GPT to copy a bit](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt) · [Python](docs/labs/tiny_gpt.py) | Predict the best possible mean loss over four positions if the last prediction is perfect and the first three remain fair coins. | [Andrej Karpathy · nanoGPT](https://github.com/karpathy/nanoGPT) |
| [Sample with temperature and top-k](https://dmoliveira.github.io/pytorch-atlas/#lesson/decode) · [Python](docs/labs/decode.py) | If k is one and every row has a unique maximum, can raising the temperature introduce a different character? | [Andrej Karpathy · The Unreasonable Effectiveness of Recurrent Neural Networks (2015)](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) |

### 16 · Training diagnostics

Find impossible batches, fading signals and subtle optimizer differences.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/activation) · [Open notebook](docs/notebooks/16.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [Overfit eight examples on purpose](https://dmoliveira.github.io/pytorch-atlas/#lesson/one_batch) · [Python](docs/labs/one_batch.py) | In the contradictory batch, how many of the eight labels can a deterministic model get right at most? | [Andrej Karpathy · A Recipe for Training Neural Networks (2019)](https://karpathy.github.io/2019/04/25/recipe/) |
| [Watch a signal cross twenty layers](https://dmoliveira.github.io/pytorch-atlas/#lesson/init_depth) · [Python](docs/labs/init_depth.py) | If the second moment halves at every layer, what fraction remains after twenty layers? | [He et al. · Delving Deep into Rectifiers (2015)](https://arxiv.org/abs/1502.01852) |
| [Identify who shares a normalization statistic](https://dmoliveira.github.io/pytorch-atlas/#lesson/norm_axes) · [Python](docs/labs/norm_axes.py) | Change only the last row by a large amount. Which normalization can alter the first row in training mode? | [Ioffe & Szegedy · Batch Normalization (2015)](https://arxiv.org/abs/1502.03167) |
| [Separate weight decay from the gradient](https://dmoliveira.github.io/pytorch-atlas/#lesson/adam_decay) · [Python](docs/labs/adam_decay.py) | Which optimizer will subtract nearly the same absolute amount from both starting values? | [Loshchilov & Hutter · Decoupled Weight Decay Regularization (2017)](https://arxiv.org/abs/1711.05101) |

## Classical ML

[<img alt="Classical ML study path" src="docs/assets/editions/geometry.webp" width="480">](https://dmoliveira.github.io/pytorch-atlas/#classics/geometry)

Work from Fisher’s iris measurements to uncertainty sets. Compare the boundaries, assumptions and costs of competing models.

[Review the prerequisite](https://dmoliveira.github.io/pytorch-atlas/#lesson/splits) · [Open this path](https://dmoliveira.github.io/pytorch-atlas/#classics/geometry)

### 17 · Decision boundaries

Compare neighbors, perceptrons and support vectors on small datasets.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/margin) · [Open notebook](docs/notebooks/17.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [Classify Fisher’s iris flowers](https://dmoliveira.github.io/pytorch-atlas/#lesson/iris_neighbors) · [Python](docs/labs/iris_neighbors.py) | Which species is likely to be easier to distinguish if its petals are much shorter than those of the other two? | [Fisher · Iris dataset (1936), UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris) |
| [Learn a line one mistake at a time](https://dmoliveira.github.io/pytorch-atlas/#lesson/perceptron) · [Python](docs/labs/perceptron.py) | The weights start at zero. On the first negative example [0, 0, 1], what is the first update? | [Rosenblatt · The Perceptron (1958)](https://web.stanford.edu/class/psych209a/ReadingsByDate/01_30/Rosenblatt58Perceptron.pdf) |
| [Meet the support vectors](https://dmoliveira.github.io/pytorch-atlas/#lesson/margins) · [Python](docs/labs/margins.py) | If the signed score of a point is 0.4, is it classified correctly and how much hinge loss does it incur? | [Cortes & Vapnik · Support-Vector Networks (1995)](https://homepages.math.uic.edu/~lreyzin/papers/cortes95.pdf) |
| [Unroll a circle with a feature map](https://dmoliveira.github.io/pytorch-atlas/#lesson/kernel_map) · [Python](docs/labs/kernel_map.py) | Which vector in the three-dimensional feature space computes squared radius by a dot product? | [scikit-learn · Support vector machines and kernels](https://scikit-learn.org/stable/modules/svm.html) |

### 18 · Unsupervised structure

Compress, cluster and separate curved groups with a graph.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/cluster) · [Open notebook](docs/notebooks/18.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [Compress handwritten digits with SVD](https://dmoliveira.github.io/pytorch-atlas/#lesson/pca) · [Python](docs/labs/pca.py) | What would a decoder with zero retained directions show for every image? | [scikit-learn · Principal component analysis](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) |
| [Track the two halves of k-means](https://dmoliveira.github.io/pytorch-atlas/#lesson/lloyd) · [Python](docs/labs/lloyd.py) | All addresses assigned to one depot lie at 0, 1 and 8. Which location minimizes squared distance? Would absolute distance give the same answer? | [Lloyd · Least Squares Quantization in PCM (1982)](https://evasion.inrialpes.fr/Membres/Franck.Hetroy/Teaching/ProjetsImage/2007/Bib/lloyd-1982.pdf) |
| [Give a point two possible homes](https://dmoliveira.github.io/pytorch-atlas/#lesson/gaussian_em) · [Python](docs/labs/gaussian_em.py) | If both Gaussians have equal variance and equal prior mass, how much responsibility does each take for a point exactly halfway between their means? | [scikit-learn · Gaussian mixture models and EM](https://scikit-learn.org/stable/modules/mixture.html) |
| [Separate two moons with a graph](https://dmoliveira.github.io/pytorch-atlas/#lesson/spectral) · [Python](docs/labs/spectral.py) | What happens to a constant vector when multiplied by the Laplacian? | [von Luxburg · A Tutorial on Spectral Clustering (2007)](https://arxiv.org/abs/0711.0189) |

### 19 · Trees & ensembles

Grow a split, vote with trees and correct residuals step by step.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/tree) · [Open notebook](docs/notebooks/19.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [Choose a split like a tree](https://dmoliveira.github.io/pytorch-atlas/#lesson/cart) · [Python](docs/labs/cart.py) | For four packages of each class at the root, what is the initial impurity? | [scikit-learn · Decision trees and CART](https://scikit-learn.org/stable/modules/tree.html) |
| [Predict with the trees that missed a row](https://dmoliveira.github.io/pytorch-atlas/#lesson/bagging) · [Python](docs/labs/bagging.py) | With 60 trees on 150 rows, roughly how many eligible votes do you expect per row? | [Breiman · Random Forests (2001)](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf) |
| [Reweight the mistakes of a weak learner](https://dmoliveira.github.io/pytorch-atlas/#lesson/adaboost) · [Python](docs/labs/adaboost.py) | A stump misses two of eight equally weighted labels. What is its vote, and what fraction of the next round’s weight will those two labels share? | [Freund & Schapire · A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting (1997)](https://cseweb.ucsd.edu/~yfreund/papers/adaboost.pdf) |
| [Fit the errors left by a model](https://dmoliveira.github.io/pytorch-atlas/#lesson/boosting) · [Python](docs/labs/boosting.py) | If the starting prediction is the training mean, what is the mean of the first residual vector? | [Friedman · Greedy Function Approximation, A Gradient Boosting Machine (2001)](https://boosting.org/papers/Fri99.pdf) |

### 20 · Reliable predictions

Measure probability quality, calibrate scores and build intervals.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/calibrate) · [Open notebook](docs/notebooks/20.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [Score forecasts that make identical decisions](https://dmoliveira.github.io/pytorch-atlas/#lesson/brier) · [Python](docs/labs/brier.py) | Which constant probability minimizes the Brier score on these ten observations? | [scikit-learn · Probability calibration](https://scikit-learn.org/stable/modules/calibration.html) |
| [Cool an overconfident classifier](https://dmoliveira.github.io/pytorch-atlas/#lesson/calibration) · [Python](docs/labs/calibration.py) | If the logits were multiplied by three, which temperature would restore the original probabilities in the population? | [Guo et al. · On Calibration of Modern Neural Networks (2017)](https://proceedings.mlr.press/v70/guo17a.html) |
| [How many alerts will be useful?](https://dmoliveira.github.io/pytorch-atlas/#lesson/prevalence) · [Python](docs/labs/prevalence.py) | At a 1 percent fault rate in a batch of 10,000 parts, how many true and false alerts do you expect? | [Saito & Rehmsmeier · Precision and recall for imbalanced datasets (2015)](https://doi.org/10.1371/journal.pone.0118432) |
| [Build a prediction interval from residuals](https://dmoliveira.github.io/pytorch-atlas/#lesson/conformal) · [Python](docs/labs/conformal.py) | With 199 calibration examples and 90 percent target coverage, which one-based rank should you use? | [Angelopoulos & Bates · A Gentle Introduction to Conformal Prediction (2021)](https://arxiv.org/abs/2107.07511) |

## Architectures

[<img alt="Architectures study path" src="docs/assets/editions/vision.webp" width="480">](https://dmoliveira.github.io/pytorch-atlas/#classics/vision)

Revisit the ideas behind image recognition, sequence translation, recommendations and graph networks. Test what each architecture preserves or forgets.

[Review the prerequisite](https://dmoliveira.github.io/pytorch-atlas/#lesson/nonlinear) · [Open this path](https://dmoliveira.github.io/pytorch-atlas/#classics/vision)

### 21 · From LeNet to ViT

Classify digits, trace skip paths, localize evidence and tokenize images.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/patches) · [Open notebook](docs/notebooks/21.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [Shrink LeNet and shift a digit](https://dmoliveira.github.io/pytorch-atlas/#lesson/lenet) · [Python](docs/labs/lenet.py) | After two 2 by 2 pooling steps, how many features reach the first dense layer if the second convolution has 16 channels? | [LeCun et al. · Gradient-Based Learning Applied to Document Recognition (1998)](https://bottou.org/papers/lecun-98h) |
| [Trace the identity path of a residual block](https://dmoliveira.github.io/pytorch-atlas/#lesson/residual) · [Python](docs/labs/residual.py) | What is the input derivative of the sum of the final coordinates after eight residual blocks? | [He et al. · Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385) |
| [Locate the evidence for a vertical bar](https://dmoliveira.github.io/pytorch-atlas/#lesson/gradcam) · [Python](docs/labs/gradcam.py) | For 8 by 8 maps and a linear head after global averaging, what constant divides each classifier weight in the gradient? | [Selvaraju et al. · Grad-CAM (2017)](https://arxiv.org/abs/1610.02391) |
| [Turn image patches into transformer tokens](https://dmoliveira.github.io/pytorch-atlas/#lesson/patches) · [Python](docs/labs/patches.py) | How many input coefficients does a single 4 by 4 RGB patch contain? What shape reaches the encoder at width 12 and batch size two? | [Dosovitskiy et al. · An Image Is Worth 16x16 Words (2020)](https://arxiv.org/abs/2010.11929) |

### 22 · Memory & alignment

Follow recurrent gradients, open an LSTM cell and align two sequences.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/memorygate) · [Open notebook](docs/notebooks/22.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [Follow a gradient through time](https://dmoliveira.github.io/pytorch-atlas/#lesson/through_time) · [Python](docs/labs/through_time.py) | With w = 1.2, h₀ = 0 and 30 steps, does a zero final state imply a zero gradient? | [Pascanu, Mikolov & Bengio · On the difficulty of training recurrent neural networks (2013)](https://proceedings.mlr.press/v28/pascanu13.html) |
| [Open the gates of an LSTM](https://dmoliveira.github.io/pytorch-atlas/#lesson/lstm_cell) · [Python](docs/labs/lstm_cell.py) | With input gates shut and a constant forget factor of 0.9, what fraction of a stored value remains after ten steps? | [Hochreiter & Schmidhuber · Long Short-Term Memory (1997)](https://pubmed.ncbi.nlm.nih.gov/9377276/) |
| [Teach an encoder and decoder to reverse a string](https://dmoliveira.github.io/pytorch-atlas/#lesson/seq2seq) · [Python](docs/labs/seq2seq.py) | For an input [1, 2, 3], what should the three teacher-forced decoder inputs be if zero is the start symbol? | [Sutskever, Vinyals & Le · Sequence to Sequence Learning with Neural Networks (2014)](https://arxiv.org/abs/1409.3215) |
| [Align a decoder with padded source words](https://dmoliveira.github.io/pytorch-atlas/#lesson/alignment) · [Python](docs/labs/alignment.py) | Two examples have four and two real source tokens. How many nonzero probabilities should each query row have for each example? | [Bahdanau, Cho & Bengio · Neural Machine Translation by Jointly Learning to Align and Translate (2014)](https://arxiv.org/abs/1409.0473) |

### 23 · Learning embeddings

Train with negative examples, pairwise ranks and contrastive views.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/contrast) · [Open notebook](docs/notebooks/23.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [Teach a word to predict its neighbors](https://dmoliveira.github.io/pytorch-atlas/#lesson/skipgram) · [Python](docs/labs/skipgram.py) | What signs should the dot products have for “drum beat” and “drum orbit” after training? | [Mikolov et al. · Distributed Representations of Words and Phrases (2013)](https://arxiv.org/abs/1310.4546) |
| [Retrieve passages with two towers](https://dmoliveira.github.io/pytorch-atlas/#lesson/towers) · [Python](docs/labs/towers.py) | After reordering the passage vectors, is the correct index still the same as the query row? | [Karpukhin et al. · Dense Passage Retrieval (2020)](https://arxiv.org/abs/2004.04906) |
| [Rank a saved item above an unseen one](https://dmoliveira.github.io/pytorch-atlas/#lesson/pairwise) · [Python](docs/labs/pairwise.py) | Add five to all scores for one user. Should that user’s pairwise data loss move? | [Rendle et al. · BPR, Bayesian Personalized Ranking from Implicit Feedback (2009)](https://arxiv.org/abs/1205.2618) |
| [Find a second view among distractors](https://dmoliveira.github.io/pytorch-atlas/#lesson/contrastive) · [Python](docs/labs/contrastive.py) | What is the loss per anchor if all eight embeddings collapse to the same nonzero vector? | [Chen et al. · A Simple Framework for Contrastive Learning of Visual Representations (2020)](https://arxiv.org/abs/2002.05709) |

### 24 · Graph networks

Mix neighboring features, permute labels and learn where to attend.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/neighbors) · [Open notebook](docs/notebooks/24.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [Exchange messages on a path](https://dmoliveira.github.io/pytorch-atlas/#lesson/gcn) · [Python](docs/labs/gcn.py) | How many rounds are required before a signal at the first sensor can change the fourth? | [Kipf & Welling · Semi-Supervised Classification with Graph Convolutional Networks (2016)](https://arxiv.org/abs/1609.02907) |
| [Rename the nodes without changing the graph](https://dmoliveira.github.io/pytorch-atlas/#lesson/equivariance) · [Python](docs/labs/equivariance.py) | After a permutation, should the first output row equal the original first row or the row selected by the first permutation index? | [Bronstein et al. · Geometric Deep Learning (2021)](https://arxiv.org/abs/2104.13478) |
| [Let a node weigh its neighbors](https://dmoliveira.github.io/pytorch-atlas/#lesson/gat) · [Python](docs/labs/gat.py) | Node zero can hear itself and node one. If node three changes, which entries of node zero’s attention row can move in one layer? | [Veličković et al. · Graph Attention Networks (2017)](https://arxiv.org/abs/1710.10903) |
| [Learn from two labeled nodes](https://dmoliveira.github.io/pytorch-atlas/#lesson/node_labels) · [Python](docs/labs/node_labels.py) | Can unlabeled nodes influence training even though their target labels are absent from the loss? | [Kipf & Welling · Semi-Supervised Classification with Graph Convolutional Networks (2016)](https://arxiv.org/abs/1609.02907) |

## Modern methods

[<img alt="Modern methods study path" src="docs/assets/editions/frontier.webp" width="480">](https://dmoliveira.github.io/pytorch-atlas/#classics/frontier)

Explore decision-making and generative modeling in tiny worlds. Then make inference cheaper and check which results survive.

[Review the prerequisite](https://dmoliveira.github.io/pytorch-atlas/#lesson/attention) · [Open this path](https://dmoliveira.github.io/pytorch-atlas/#classics/frontier)

### 25 · Reinforcement learning

Explore a bandit and teach two agents to find a reward.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/bellman) · [Open notebook](docs/notebooks/25.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [How expensive is exploration?](https://dmoliveira.github.io/pytorch-atlas/#lesson/bandit) · [Python](docs/labs/bandit.py) | For true means 0.4, 0.55 and 0.7, what is the one-step pseudo-regret of choosing the first route if it succeeds? | [Sutton & Barto · Reinforcement Learning, An Introduction (2nd ed., 2018)](https://www.stat.cmu.edu/~brian/peem/brainstorming%20talk%20I%20gave%20in%20networkshop/Reinforcement%20Learning/RLbook2018.pdf) |
| [Send a reward backward through a grid](https://dmoliveira.github.io/pytorch-atlas/#lesson/bellman) · [Python](docs/labs/bellman.py) | At discount 0.9, what value reaches the upper-left corner after four sweeps? | [David Silver · Reinforcement Learning, Planning by Dynamic Programming](https://www.davidsilver.uk/teaching/) |
| [Learn the corridor from experience](https://dmoliveira.github.io/pytorch-atlas/#lesson/q_learning) · [Python](docs/labs/q_learning.py) | A walker at square three goes right. Should the target include a discounted estimate of a next action? | [Watkins & Dayan · Q-learning (1992)](https://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf) |
| [Replace the Q-table with a tiny network](https://dmoliveira.github.io/pytorch-atlas/#lesson/replay) · [Python](docs/labs/replay.py) | If a sample enters square four, can arbitrary network predictions for square four change its target? | [Mnih et al. · Playing Atari with Deep Reinforcement Learning (2013)](https://arxiv.org/abs/1312.5602) |

### 26 · Latent generators

Differentiate through samples and train miniature VAEs and GANs.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/latent) · [Open notebook](docs/notebooks/26.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [Differentiate through a random draw](https://dmoliveira.github.io/pytorch-atlas/#lesson/reparam) · [Python](docs/labs/reparam.py) | At mean 0.7 and log variance zero, what are the two population derivatives? | [Kingma & Welling · Auto-Encoding Variational Bayes (2013)](https://arxiv.org/abs/1312.6114) |
| [Generate four-bit patterns with a VAE](https://dmoliveira.github.io/pytorch-atlas/#lesson/vae) · [Python](docs/labs/vae.py) | If four independent fair bits were generated without using the data, what fraction of the 16 possible strings would be valid? | [Kingma & Welling · Auto-Encoding Variational Bayes (2013)](https://arxiv.org/abs/1312.6114) |
| [Why change the generator’s objective?](https://dmoliveira.github.io/pytorch-atlas/#lesson/gan_loss) · [Python](docs/labs/gan_loss.py) | At a fake logit of −10, which objective gives a derivative with magnitude close to one? | [Goodfellow et al. · Generative Adversarial Nets (2014)](https://arxiv.org/abs/1406.2661) |
| [Alternate two optimizers in a tiny GAN](https://dmoliveira.github.io/pytorch-atlas/#lesson/adversary) · [Python](docs/labs/adversary.py) | If both distributions have the same unit variance, which shift would make them identical? | [Goodfellow et al. · Generative Adversarial Nets (2014)](https://arxiv.org/abs/1406.2661) |

### 27 · Diffusion models

Corrupt a signal, learn its noise and generate points in reverse.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/diffusion) · [Open notebook](docs/notebooks/27.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [Jump directly to a noisy timestep](https://dmoliveira.github.io/pytorch-atlas/#lesson/diffuse) · [Python](docs/labs/diffuse.py) | If the cumulative retention ᾱ is 0.25 and x₀ is 2, what mean and variance should the noisy observations have? | [Ho, Jain & Abbeel · Denoising Diffusion Probabilistic Models (2020)](https://arxiv.org/abs/2006.11239) |
| [Derive an exact denoiser for two points](https://dmoliveira.github.io/pytorch-atlas/#lesson/posterior) · [Python](docs/labs/posterior.py) | What should the estimate be at y = 0, and is that estimate a possible clean sample? | [Luo · Understanding Diffusion Models, A Unified Perspective (2022)](https://arxiv.org/abs/2208.11970) |
| [Train a time-conditioned noise predictor](https://dmoliveira.github.io/pytorch-atlas/#lesson/noise_net) · [Python](docs/labs/noise_net.py) | Near pure noise, should a good predictor return something closer to the noisy input or to zero? | [Ho, Jain & Abbeel · Denoising Diffusion Probabilistic Models (2020)](https://arxiv.org/abs/2006.11239) |
| [Run a deterministic reverse trajectory](https://dmoliveira.github.io/pytorch-atlas/#lesson/ddim) · [Python](docs/labs/ddim.py) | With a single jump from almost pure noise to a clean estimate, will most samples land near zero or near the valid modes? | [Song, Meng & Ermon · Denoising Diffusion Implicit Models (2020)](https://arxiv.org/abs/2010.02502) |

### 28 · Efficient inference

Distill, adapt, quantize and cache a decoder’s keys and values.

[Explore the diagram](https://dmoliveira.github.io/pytorch-atlas/#play/lowrank) · [Open notebook](docs/notebooks/28.ipynb)

| Lab | Before you run | Original reading |
| --- | --- | --- |
| [Teach a student with soft targets](https://dmoliveira.github.io/pytorch-atlas/#lesson/distill) · [Python](docs/labs/distill.py) | For teacher scores [7, 3, 0], which of the two losing classes should receive more probability after smoothing? | [Hinton, Vinyals & Dean · Distilling the Knowledge in a Neural Network (2015)](https://arxiv.org/abs/1503.02531) |
| [Train and merge a low-rank adapter](https://dmoliveira.github.io/pytorch-atlas/#lesson/lora) · [Python](docs/labs/lora.py) | With 16 inputs, 12 outputs and rank two, how many weights can the adapter train? How many would a full update need? | [Hu et al. · LoRA, Low-Rank Adaptation of Large Language Models (2021)](https://arxiv.org/abs/2106.09685) |
| [Spend an integer scale on each channel](https://dmoliveira.github.io/pytorch-atlas/#lesson/int8) · [Python](docs/labs/int8.py) | If the largest magnitude is 127, which weights round to zero under a single tensor-wide scale? | [Jacob et al. · Quantization and Training of Neural Networks (2017)](https://arxiv.org/abs/1712.05877) |
| [Cache keys and values without changing the answer](https://dmoliveira.github.io/pytorch-atlas/#lesson/kv_cache) · [Python](docs/labs/kv_cache.py) | For batch one, two heads, six positions, head width four and float32, how many bytes do the keys and values together occupy? | [Hugging Face Transformers · How caching works](https://huggingface.co/docs/transformers/en/cache_explanation) |
