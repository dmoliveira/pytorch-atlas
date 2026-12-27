[![PyTorch Atlas — an interactive deep learning course for computer science and engineering](artwork/banner.png)](https://dmoliveira.github.io/pytorch-atlas/)

<div align="center">

[![Open the course](https://img.shields.io/badge/Open_the_course-GitHub_Pages-e44920?style=flat-square&logo=github&logoColor=white)](https://dmoliveira.github.io/pytorch-atlas/)
[![Python](https://img.shields.io/badge/Python-3.11–3.13-326b9b?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](docs/labs/)
[![Course checks](https://github.com/dmoliveira/pytorch-atlas/actions/workflows/course.yml/badge.svg)](https://github.com/dmoliveira/pytorch-atlas/actions/workflows/course.yml)
[![License](https://img.shields.io/badge/License-MIT-17745a?style=flat-square)](LICENSE)
[![Discussions](https://img.shields.io/badge/Community-Discussions-633f97?style=flat-square&logo=github)](https://github.com/dmoliveira/pytorch-atlas/discussions)
[![Stripe](https://img.shields.io/badge/Support-Stripe-635BFF?style=flat-square&logo=stripe&logoColor=white)](https://buy.stripe.com/8x200i8bSgVe3Vl3g8bfO00)

**[Start learning](https://dmoliveira.github.io/pytorch-atlas/#lesson/shapes) · [All lessons](https://dmoliveira.github.io/pytorch-atlas/#library) · [Workshops](https://dmoliveira.github.io/pytorch-atlas/#library/workshop) · [Apply](https://dmoliveira.github.io/pytorch-atlas/#library/apply) · [Quizzes](https://dmoliveira.github.io/pytorch-atlas/#library/quiz) · [Study the classics](https://dmoliveira.github.io/pytorch-atlas/#classics) · [Open the playground](https://dmoliveira.github.io/pytorch-atlas/#play) · [Write Python](https://dmoliveira.github.io/pytorch-atlas/#exercises) · [Choose a project](https://dmoliveira.github.io/pytorch-atlas/#projects) · [Ask a question](https://github.com/dmoliveira/pytorch-atlas/discussions/categories/q-a)**

</div>

## 🧭 What happens if you double the learning rate?

[Move the slider](https://dmoliveira.github.io/pytorch-atlas/#play/descent) and watch a point cross a loss surface. Derive the next step on paper. Run [the Python experiment](docs/labs/descent.py) and explain why one trajectory converges while another bounces forever.

The [**112 lessons**](LESSONS.md) start with basic Python and build toward a working GPT, distributed training and efficient inference. A laptop CPU is enough for the main path. The labs use locally generated data or datasets bundled with a library.

Each lesson includes a worked calculation, an interactive figure and three runnable Python programs. Trace the main lab, test one assumption in a second experiment and repair a faulty line. In the workshop, change one condition across several runs, plot the results and predict what happens in a new case. Every lesson then gives you a two-part application problem with independent hints, a worked solution and a short Python check. Finish with two knowledge checks that give a different hint for each mistaken answer.

| If you have… | Try this |
| --- | --- |
| 10 minutes | [Slide a convolution over an edge](https://dmoliveira.github.io/pytorch-atlas/#play/kernels), [hear aliasing](https://dmoliveira.github.io/pytorch-atlas/#play/signals) or [unmask attention](https://dmoliveira.github.io/pytorch-atlas/#play/attention). |
| One afternoon | [Train a digit classifier](https://dmoliveira.github.io/pytorch-atlas/#lesson/digits), inspect the confusion matrix and build a linear baseline. |
| One semester | Pick a [project](https://dmoliveira.github.io/pytorch-atlas/#projects), run the baseline, keep a record of your work and ask a peer to reproduce a claim. |
| Several years | Work through the eight suggested semesters. Keep your reports, unsuccessful runs and peer reviews as a portfolio. |

## 🧪 Investigate a result

The 112 workshops include 540 recorded settings and 112 new cases to solve. Select a column to plot its values, then choose a bar to compare two settings. Start in the browser or download the Python program and change the experiment. [Browse workshops](https://dmoliveira.github.io/pytorch-atlas/#library/workshop)

| Topic | What to investigate |
| --- | --- |
| [Tensors](https://dmoliveira.github.io/pytorch-atlas/#lesson/shapes/workshop) | Two sensors report temperatures at irregular intervals. Find out how a gap in the log changes the time-weighted mean. |
| [Distributed training](https://dmoliveira.github.io/pytorch-atlas/#lesson/parallel/workshop) | Run two CPU workers on unequal batches. Derive the scaling that makes their reduced gradient agree with a single full batch. |
| [Vision](https://dmoliveira.github.io/pytorch-atlas/#lesson/gradcam/workshop) | Remove the six strongest feature locations from a digit classifier. Compare the score change with erasing the corresponding pixels. |
| [Diffusion](https://dmoliveira.github.io/pytorch-atlas/#lesson/ddim/workshop) | Predict how much variance a deterministic sampler retains after three steps with an exact denoiser. |
| [Inference](https://dmoliveira.github.io/pytorch-atlas/#lesson/kv_cache/workshop) | Check two caches against full attention. Count the extra bytes written by repeated concatenation. |

## 🧩 Apply the idea to a new problem

The [application library](https://dmoliveira.github.io/pytorch-atlas/#library/apply) contains 112 problems with 224 numerical checks. Start with a scenario, calculate an intermediate result and use it to make a second prediction. Enter numbers or fractions, check both answers and compare your reasoning with the Python calculation.

- [Detect a data leak](https://dmoliveira.github.io/pytorch-atlas/#lesson/splits/apply) by finding the last training day with a complete three-day outcome window.
- [Audit gradient clipping](https://dmoliveira.github.io/pytorch-atlas/#lesson/accumulate/apply) by comparing a globally clipped gradient with two locally clipped ones.
- [Review a converted classifier](https://dmoliveira.github.io/pytorch-atlas/#lesson/coreml/apply) by checking both its maximum logit error and the decisions that changed.
- [Inspect a cache budget](https://dmoliveira.github.io/pytorch-atlas/#lesson/kv_cache/apply) by calculating the cost per token and the longest sequence that would fit.

## 🎓 Take a project from baseline to peer review

Each of the [eight semester projects](https://dmoliveira.github.io/pytorch-atlas/#projects) starts with a runnable experiment. Compare three methods across several conditions, choose a reference and calculate the differences. Each project includes a Python file, a notebook, a worked decision and six milestones covering twelve weeks.

| Starting point | What the comparison reveals |
| --- | --- |
| [Calibrate a sensor](https://dmoliveira.github.io/pytorch-atlas/#project/calibration) | The neural network improves near the wall and loses ground farther away. Which error matters for stopping a robot? |
| [Build a reliable input pipeline](https://dmoliveira.github.io/pytorch-atlas/#project/pipeline) | Two unsharded readers emit 46 rows for 23 event IDs. Partition the Parquet files and check every ID. |
| [Design a visual inspector](https://dmoliveira.github.io/pytorch-atlas/#project/vision) | Vertical augmentation gains 34.31 percentage points on shifted digits and loses 14 correct predictions on clean inputs. |
| [Forecast a machine signal](https://dmoliveira.github.io/pytorch-atlas/#project/forecast) | Compare a persistence rule, a linear model and a GRU over four horizons. |
| [Recommend a reading list](https://dmoliveira.github.io/pytorch-atlas/#project/reading) | The best method at rank one can lose at rank ten. Check the result separately for new readers. |
| [Train a miniature language model](https://dmoliveira.github.io/pytorch-atlas/#project/language) | Compare a trained decoder, a bigram table and a rule that infers the next symbol from two tokens. |
| [Scale one training job](https://dmoliveira.github.io/pytorch-atlas/#project/scaling) | Compare single-process SGD with two Gloo workers. Recover the same trajectory by correcting unequal batch weights. |
| [Defend a deployment decision](https://dmoliveira.github.io/pytorch-atlas/#project/deployment) | Count changed decisions under weight rounding and test a review rule when inputs drift. |

Use **My evidence** to record your commands, results and decisions. **Download report** creates a Markdown draft with your notes and the reference measurements. Share the draft when you are ready. [Project files and peer review guide](PROJECTS.md)

## 🔎 Follow one question through a lesson

How can a GPT copy the first bit correctly in all 16 examples and still have an average loss near 0.52? In [the pocket GPT lesson](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt), the last prediction asks for the first bit again. The earlier predictions ask for unseen independent bits. Keeping these tasks separate changes what a good loss looks like.

1. [Count the possible next bits](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt/worked). Calculate the lowest expected loss, then [change the sequence length](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt/figure).
2. [Train the small decoder](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt/lab). [Trace the labels and attention mask](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt/walkthrough) and [check the information limit by counting prefixes](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt/experiment).
3. [Repair a target that gives the answer away](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt/debug). Try both edits. Download the current Python file or edit the marked line in [notebook 15](docs/notebooks/15.ipynb).
4. [Train with and without a causal mask](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt/workshop). Flip the final input bit and see which earlier predictions move. Explain why one model reaches 64 correct tokens and the other stops at 40.
5. [Count the valid targets](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt/apply) in two padded sentences. Derive the total negative log likelihood of a uniform predictor.
6. [Design a harder test](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt/challenge). What evidence would convince you the model can copy a longer sequence?

Other starting points include [centering two temperature traces](https://dmoliveira.github.io/pytorch-atlas/#lesson/shapes/worked), [finding a missing gradient](https://dmoliveira.github.io/pytorch-atlas/#lesson/scalar_graph/debug), [examining negative evidence in Grad-CAM](https://dmoliveira.github.io/pytorch-atlas/#lesson/gradcam/experiment), [uneven batches across replicas](https://dmoliveira.github.io/pytorch-atlas/#lesson/parallel/figure) and [budgeting a key-value cache](https://dmoliveira.github.io/pytorch-atlas/#lesson/kv_cache/challenge).

## 🛠️ Write the missing function

[**28 coding exercises**](https://dmoliveira.github.io/pytorch-atlas/#exercises) pair each module with a Python starter, tests and a worked implementation. Try the [backpropagation problem](https://dmoliveira.github.io/pytorch-atlas/#exercise/13). It uses just Python. Download [13.py](docs/exercises/13.py), or run the last code cell of [notebook 13](docs/notebooks/13.ipynb) on its own.

For `y = x × x + x` at `x = 3`, the two product edges each send back 3 and the direct edge adds 1. Write a backward pass that gets 7, then make it work on any ordered graph. Replace `raise PendingExercise` and run `python 13.py` from the download folder. The tests cover shared inputs, disconnected nodes, zero slopes and a deep chain.

| Practice | A case that can break an implementation |
| --- | --- |
| [Pad a batch](https://dmoliveira.github.io/pytorch-atlas/#exercise/03) | Zero is both a real ID and the padding value. |
| [Mask attention](https://dmoliveira.github.io/pytorch-atlas/#exercise/09) | A padded query has no valid keys. Check its gradients. |
| [Weight DDP loss](https://dmoliveira.github.io/pytorch-atlas/#exercise/11) | Workers process 1, 3 and 2 examples in one synchronized step. |
| [Extract image patches](https://dmoliveira.github.io/pytorch-atlas/#exercise/21) | A shape-correct reshape mixes adjacent patches. |
| [Calculate KV cache size](https://dmoliveira.github.io/pytorch-atlas/#exercise/28) | Several query heads share each stored key and value. |

Browse the [file index](EXERCISES.md) for all starters, workbooks and solutions. The tests run in your own Python environment. Use **I passed the checks** to record completion in your browser. Progress is self-reported and independent of the lesson quizzes.

## ✍️ Train and inspect models in your browser

[**Train a network**](https://dmoliveira.github.io/pytorch-atlas/#live/train) · Fit moons, rings, noisy XOR or twin spirals. Compare a linear boundary with a tanh network on the same split. Step through an update, rotate the probability surface, download the run and reproduce it [in PyTorch](examples/decision_surface.py).

<details>
<summary>Preview a twin-spiral experiment</summary>

[![Three-dimensional probability surface and training curves for two interlocking spirals at step 250](artwork/spirals.png)](https://dmoliveira.github.io/pytorch-atlas/#live/train/spirals,12,0.1,0.001,250,3d,-33,train)

[Resume this run at step 250](https://dmoliveira.github.io/pytorch-atlas/#live/train/spirals,12,0.1,0.001,250,3d,-33,train)

</details>

[**Draw a digit**](https://dmoliveira.github.io/pytorch-atlas/#live/digits) · Start with sample 2 and seed 17. Shift the 7 one column to the right. A network that trained on centered data picks 1. Its companion, trained with translations, still picks 7. Draw your own counterexample, compare the class scores and rotate the stack of learned feature maps.

[**Step through a character GPT**](https://dmoliveira.github.io/pytorch-atlas/#live/language) · Change “bridge” to “oak” and watch the owl start meowing. Inspect a causal attention matrix, switch heads, force the next character or sample at different temperatures. Try to explain the first error using the logits.

The first experiment trains locally in JavaScript. The other two load weights trained in PyTorch and run predictions on your device. Inputs stay in the browser. The [worked comparisons](LIVE.md) include the tensor shapes, scores, memory calculation and a way to reproduce the models from a fresh checkout.

## 🧠 Build the classics

Start with [Andrej Karpathy’s *Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html). Use the lectures alongside these independent, small-scale investigations. The examples use original code and locally generated data. Each lesson links to the paper, project or technical reference it draws on.

| Follow the idea | Try it in Atlas | A question to take away |
| --- | --- | --- |
| [micrograd](https://github.com/karpathy/micrograd) | [Trace a scalar graph](https://dmoliveira.github.io/pytorch-atlas/#play/graph) and [write the backward pass](docs/labs/scalar_graph.py) | If x appears three times, where do its derivatives meet? |
| [makemore](https://github.com/karpathy/makemore) and [Bengio et al.](https://www.jmlr.org/papers/v3/bengio03a.html) | [Give a robot a name](https://dmoliveira.github.io/pytorch-atlas/#lesson/bigrams) and [extend its context](docs/labs/context_mlp.py) | When is the last letter insufficient? |
| [minbpe](https://github.com/karpathy/minbpe) | [Replay ordered merges](https://dmoliveira.github.io/pytorch-atlas/#play/merges) and [round-trip an emoji](docs/labs/byte_pairs.py) | Can several tokens represent one character? |
| [nanoGPT](https://github.com/karpathy/nanoGPT) and [Vaswani et al.](https://arxiv.org/abs/1706.03762) | [Train a bit copier](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt) and [decode an animal call](https://dmoliveira.github.io/pytorch-atlas/#study/language) | Why can a perfect copier still have nonzero loss? |
| [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) | [Break an eight-row batch](docs/labs/one_batch.py) | How can you prove one labeling task is impossible? |

Explore the [full annotated reading guide](CLASSICS.md) for the 64 classics labs. Continue into Fisher’s iris measurements, LeCun’s document recognition, Bahdanau’s alignment model, Sutton and Barto’s reinforcement learning and Ho’s diffusion models. The course demonstrates selected ideas at laptop scale. It makes no claims about reproducing the original benchmark scores.

## 📚 Curriculum

Each notebook contains four lessons, twelve lab and workshop programs, four debugging tasks, four two-part problems with Python checks, eight review questions and a module coding exercise. Run the workshop comparison, write your prediction and execute the next cell to reveal the new case. Select a module to open its first lesson. GitHub can display the notebooks without a running Python kernel.

| Module | What you will build or measure | Workbook |
| --- | --- | --- |
| **Foundations** | | |
| 01 · [Tensor fundamentals](https://dmoliveira.github.io/pytorch-atlas/#lesson/shapes) | Shapes, strides, broadcasting and a linear layer by hand | [01](docs/notebooks/01.ipynb) |
| 02 · [Gradients & optimization](https://dmoliveira.github.io/pytorch-atlas/#lesson/autograd) | Finite differences, gradient descent, accumulation and stable softmax | [02](docs/notebooks/02.ipynb) |
| 03 · [Data pipelines](https://dmoliveira.github.io/pytorch-atlas/#lesson/tables) | pandas, CSV, Parquet, leakage-free splits, padding and worker sharding | [03](docs/notebooks/03.ipynb) |
| 04 · [Neural networks](https://dmoliveira.github.io/pytorch-atlas/#lesson/regression) | Calibration, XOR, dropout and checkpoint round trips | [04](docs/notebooks/04.ipynb) |
| **Applied** | | |
| 05 · [Prediction & decision trees](https://dmoliveira.github.io/pytorch-atlas/#lesson/baseline) | scikit-learn baselines, matched XGBoost and PyTorch runs, thresholds and anomaly detection | [05](docs/notebooks/05.ipynb) |
| 06 · [Computer vision](https://dmoliveira.github.io/pytorch-atlas/#lesson/kernels) | Filters, CNNs, segmentation IoU and transfer learning mechanics | [06](docs/notebooks/06.ipynb) |
| 07 · [Signals & sequences](https://dmoliveira.github.io/pytorch-atlas/#lesson/spectrum) | SciPy FFT, rolling forecasts, GRU state and denoising | [07](docs/notebooks/07.ipynb) |
| 08 · [Recommender systems](https://dmoliveira.github.io/pytorch-atlas/#lesson/factors) | Factor models, cosine similarity, FAISS retrieval and ranking metrics | [08](docs/notebooks/08.ipynb) |
| **Advanced** | | |
| 09 · [Transformers](https://dmoliveira.github.io/pytorch-atlas/#lesson/tokens) | Token positions, causal masks, encoder blocks and a tiny Hugging Face BERT classifier | [09](docs/notebooks/09.ipynb) |
| 10 · [GPUs & neural engines](https://dmoliveira.github.io/pytorch-atlas/#lesson/devices) | CUDA, Metal, synchronized timing, mixed precision and optional Core ML inference | [10](docs/notebooks/10.ipynb) |
| 11 · [Distributed learning](https://dmoliveira.github.io/pytorch-atlas/#lesson/sampler) | Rank and worker assignment, two-process DDP and correct metric reduction | [11](docs/notebooks/11.ipynb) |
| 12 · [Experiments & deployment](https://dmoliveira.github.io/pytorch-atlas/#lesson/sweep) | Paired runs, Matplotlib curves, bootstrap intervals and inference contracts | [12](docs/notebooks/12.ipynb) |
| **[From scratch](https://dmoliveira.github.io/pytorch-atlas/#classics/language)** | | |
| 13 · [Backprop by hand](https://dmoliveira.github.io/pytorch-atlas/#lesson/scalar_graph) | Trace a scalar graph, check matrix derivatives and teach a network XOR. | [13](docs/notebooks/13.ipynb) |
| 14 · [Character models](https://dmoliveira.github.io/pytorch-atlas/#lesson/bigrams) | Count transitions and give a robot name generator a longer memory. | [14](docs/notebooks/14.ipynb) |
| 15 · [A pocket GPT](https://dmoliveira.github.io/pytorch-atlas/#lesson/byte_pairs) | Merge bytes, split attention heads and learn to recall a distant bit. | [15](docs/notebooks/15.ipynb) |
| 16 · [Training diagnostics](https://dmoliveira.github.io/pytorch-atlas/#lesson/one_batch) | Find impossible batches, fading signals and subtle optimizer differences. | [16](docs/notebooks/16.ipynb) |
| **[Classical ML](https://dmoliveira.github.io/pytorch-atlas/#classics/geometry)** | | |
| 17 · [Decision boundaries](https://dmoliveira.github.io/pytorch-atlas/#lesson/iris_neighbors) | Compare neighbors, perceptrons and support vectors on small datasets. | [17](docs/notebooks/17.ipynb) |
| 18 · [Unsupervised structure](https://dmoliveira.github.io/pytorch-atlas/#lesson/pca) | Compress, cluster and separate curved groups with a graph. | [18](docs/notebooks/18.ipynb) |
| 19 · [Trees & ensembles](https://dmoliveira.github.io/pytorch-atlas/#lesson/cart) | Grow a split, vote with trees and correct residuals step by step. | [19](docs/notebooks/19.ipynb) |
| 20 · [Reliable predictions](https://dmoliveira.github.io/pytorch-atlas/#lesson/brier) | Measure probability quality, calibrate scores and build intervals. | [20](docs/notebooks/20.ipynb) |
| **[Architectures](https://dmoliveira.github.io/pytorch-atlas/#classics/vision)** | | |
| 21 · [From LeNet to ViT](https://dmoliveira.github.io/pytorch-atlas/#lesson/lenet) | Classify digits, trace skip paths, localize evidence and tokenize images. | [21](docs/notebooks/21.ipynb) |
| 22 · [Memory & alignment](https://dmoliveira.github.io/pytorch-atlas/#lesson/through_time) | Follow recurrent gradients, open an LSTM cell and align two sequences. | [22](docs/notebooks/22.ipynb) |
| 23 · [Learning embeddings](https://dmoliveira.github.io/pytorch-atlas/#lesson/skipgram) | Train with negative examples, pairwise ranks and contrastive views. | [23](docs/notebooks/23.ipynb) |
| 24 · [Graph networks](https://dmoliveira.github.io/pytorch-atlas/#lesson/gcn) | Mix neighboring features, permute labels and learn where to attend. | [24](docs/notebooks/24.ipynb) |
| **[Modern methods](https://dmoliveira.github.io/pytorch-atlas/#classics/frontier)** | | |
| 25 · [Reinforcement learning](https://dmoliveira.github.io/pytorch-atlas/#lesson/bandit) | Explore a bandit and teach two agents to find a reward. | [25](docs/notebooks/25.ipynb) |
| 26 · [Latent generators](https://dmoliveira.github.io/pytorch-atlas/#lesson/reparam) | Differentiate through samples and train miniature VAEs and GANs. | [26](docs/notebooks/26.ipynb) |
| 27 · [Diffusion models](https://dmoliveira.github.io/pytorch-atlas/#lesson/diffuse) | Corrupt a signal, learn its noise and generate points in reverse. | [27](docs/notebooks/27.ipynb) |
| 28 · [Efficient inference](https://dmoliveira.github.io/pytorch-atlas/#lesson/distill) | Distill, adapt, quantize and cache a decoder’s keys and values. | [28](docs/notebooks/28.ipynb) |

## 🐍 Run your first lab

The [website](https://dmoliveira.github.io/pytorch-atlas/) runs the visual experiments in JavaScript. To edit and execute Python, choose **Open module in Colab** in a lesson, download its Jupyter notebook, or run a script locally. For the very first lab you only need PyTorch.

```bash
git clone https://github.com/dmoliveira/pytorch-atlas.git
cd pytorch-atlas
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python docs/labs/shapes.py
python scripts/run_experiments.py shapes
```

To try the tensor workshop, download `shapes_workshop.py` from the first lesson. Run `python shapes_workshop.py` to see the comparison. Predict the result for the new case before running `python shapes_workshop.py --reveal`. To verify the published measurements for all four workshops in module 01, run `python scripts/run_workshops.py 1` from the repository. [Open the tensor workshop](https://dmoliveira.github.io/pytorch-atlas/#lesson/shapes/workshop)

On Windows, use `py -m venv .venv` and `.venv\Scripts\Activate.ps1` in PowerShell. On Linux, a CPU-only installation can save space. Choose the matching [PyTorch build](https://pytorch.org/get-started/locally/) before installing the other packages.

- Install `python -m pip install -r extended.txt` for XGBoost, FAISS and Transformers. On macOS, XGBoost may need `brew install libomp`.
- For local notebooks, install `python -m pip install jupyterlab` and run `jupyter lab docs/notebooks`. Review any package installation instructions in the notebook before running it.
- [MPS](https://docs.pytorch.org/docs/stable/notes/mps.html) targets the Mac GPU. The optional [Core ML lab](docs/labs/coreml.py) needs Apple silicon and `python -m pip install coremltools==9.0`. Its [compute units](https://apple.github.io/coremltools/source/coremltools.models.html) permit CPU and Neural Engine inference. Inspect a device trace before claiming specific hardware placement.
- The [BERT exercise](docs/labs/tiny_bert.py) initializes a small random encoder so the lab works offline after installation. Compare it with real transfer learning as an extension.

## 🧪 Two studies to reproduce

| [A character GPT](https://dmoliveira.github.io/pytorch-atlas/#study/language) | [One pixel to the right](https://dmoliveira.github.io/pytorch-atlas/#study/digits) |
| --- | --- |
| [![Mechanical typewriter becoming tokens](docs/assets/editions/language.webp)](https://dmoliveira.github.io/pytorch-atlas/#study/language) | [![Camera and a pixelated butterfly](docs/assets/editions/vision.webp)](https://dmoliveira.github.io/pytorch-atlas/#study/digits) |
| Step through 11 checkpoints. On one synthetic split, a two-block GPT completed **34 of 36** unseen color and animal combinations exactly. [Inspect all 36](docs/character-study.json). | Move each image one column left or right. Across three paired seeds on the same split, right-shift accuracy rose from **46.4% to 90.7%** with augmentation. Clean accuracy fell from **93.5% to 91.9%**. [Inspect all six runs](docs/digit-study.json). |
| [Try a prompt](https://dmoliveira.github.io/pytorch-atlas/#live/language) · [Python source](examples/character_gpt.py) | [Draw a digit](https://dmoliveira.github.io/pytorch-atlas/#live/digits) · [Python source](examples/digit_robustness.py) |

```bash
python examples/character_gpt.py --report runs/language.json
python examples/digit_robustness.py --report runs/vision.json
```

Use a fresh report name for each run. The character study uses a fixed grammar. The digit study reuses the evaluation split that exposed the original problem. The [study notes](PROJECTS.md) suggest harder follow-ups.

## 🔬 From a lab to a system

Train a [miniature causal transformer](examples/next_symbol.py) on a sequence grammar. Test that changing future tokens leaves earlier predictions unchanged. Compare teacher-forced validation loss with greedy continuations. The two included designs change both position encoding and attention span. Try all four combinations to isolate their effects.

```bash
python examples/next_symbol.py
```

Then compare [one process with two](examples/distributed_fit.py) using the same global batch, data and optimizer schedule. Track validation error alongside throughput. Two workers can easily be slower on this small workload.

```bash
python examples/distributed_fit.py
torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29547 examples/distributed_fit.py
# Optional on a machine with two compatible GPUs and NCCL
torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29547 examples/distributed_fit.py --cuda
```

## 🎧 Study tools

Press **/** to find a concept, figure, author or Python file. Use the eleven section links in the reader to jump between the explanation and your work. **Continue learning** reopens the last section of an unfinished lesson.

- [**Interactive figures**](https://dmoliveira.github.io/pytorch-atlas/#library/figure) let you compare 1,385 settings across the 112 lessons. Use **Copy figure link** to share the selected setting. The [playground](https://dmoliveira.github.io/pytorch-atlas/#play) includes 26 additional interactive diagrams with their own calculations.
- [**Worked examples**](https://dmoliveira.github.io/pytorch-atlas/#library/worked) accept numerical answers and simple fractions such as `3/4`. Try a calculation before revealing the reasoning.
- [**Debugging exercises**](https://dmoliveira.github.io/pytorch-atlas/#library/debug) compare the actual output of a faulty line with two potential replacements. The browser displays tested results. Download the current file to make further changes in Python.
- [**Knowledge checks**](https://dmoliveira.github.io/pytorch-atlas/#library/quiz) give feedback on the selected answer. Try the [regression quiz](https://dmoliveira.github.io/pytorch-atlas/#lesson/regression/quiz), then open **Try another case** to calculate the effect of a mismatched target shape.
- [**My progress**](https://dmoliveira.github.io/pytorch-atlas/#progress) tracks numerical checks, workshop answers, application problems, repairs, coding exercises, project milestones and lesson completion. Filter the library by **Unfinished** or **Bookmarked lessons** to build a study session.

[**Quick review**](https://dmoliveira.github.io/pytorch-atlas/#practice) offers up to five questions from your due list, bookmarks, a path or any module. Try [backpropagation by hand](https://dmoliveira.github.io/pytorch-atlas/#practice/13). Expand the setup if you need the code. A missed question returns today, even after reloading. Answer a due question correctly to see the other case at the next interval. The intervals are 1, 3, 7, 14, 30, 60 and 120 days. Passing a check and completing a lesson are separate actions.

Your review schedule, predictions, notes, project evidence and other progress stay in this browser. **Export** a JSON backup in My progress before changing devices or clearing site data. **Import** replaces the current record after confirmation. Backups from the first 48 lessons still work. No account is required.

[Gradient descent](https://dmoliveira.github.io/pytorch-atlas/#lesson/descent), [convolution](https://dmoliveira.github.io/pytorch-atlas/#lesson/kernels), [attention](https://dmoliveira.github.io/pytorch-atlas/#lesson/attention), [tokenization](https://dmoliveira.github.io/pytorch-atlas/#lesson/byte_pairs), [lifting rings](https://dmoliveira.github.io/pytorch-atlas/#lesson/kernel_map), [graph messages](https://dmoliveira.github.io/pytorch-atlas/#lesson/gcn) and [denoising](https://dmoliveira.github.io/pytorch-atlas/#lesson/posterior) have short captioned films and transcripts. **Listen** reads the lesson and its tables. Pause, choose another section or adjust your pace. Resuming restarts the current sentence. **Narrated replay** speaks each caption alongside the corresponding animation. Choose a voice speed from 0.8× to 1.5×. Each scene waits for both the picture and the spoken line to finish. Select a transcript time to inspect an individual scene. With reduced motion enabled, the narration uses still frames.

Narration uses browser speech synthesis where available. Voice availability and processing depend on the browser and operating system. The downloadable MP4 files are silent.

## 🤝 Learn in public

Ask a [question](https://github.com/dmoliveira/pytorch-atlas/discussions/categories/q-a), [share a result](https://github.com/dmoliveira/pytorch-atlas/discussions/categories/show-and-tell) or [suggest a new experiment](https://github.com/dmoliveira/pytorch-atlas/discussions/categories/ideas). Include the lesson, your prediction, one change, a command and what you observed. Keep personal data out of shared examples.

See [Contributing](CONTRIBUTING.md) for the build, test and review workflow, and [Validation](VALIDATION.md) for what has actually run.

## 💜 Support this project

The study material is free. Optional donations help maintain the labs, improve the illustrations and fund new open learning projects.

[![Donate via Stripe](https://img.shields.io/badge/Donate_via_Stripe-635BFF?style=for-the-badge&logo=stripe&logoColor=white)](https://buy.stripe.com/8x200i8bSgVe3Vl3g8bfO00)

Created by **Diego Marinho** · [MIT license](LICENSE) · [Artwork and third-party credits](ARTWORK.md) · Independent educational project, unaffiliated with the PyTorch Foundation.
