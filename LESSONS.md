# PyTorch Atlas · Lesson library

Follow a lesson in order, or go straight to a figure, an experiment or a debugging exercise. Each notebook contains all four lessons in its module. Notes link to the source text, including the worked solutions.

[Foundations](#foundations) · [Applied](#applied) · [Advanced](#advanced) · [From scratch](#from-scratch) · [Classical ML](#classical-ml) · [Architectures](#architectures) · [Modern methods](#modern-methods)

[Filter the lesson library](https://dmoliveira.github.io/pytorch-atlas/#library) · [Python setup](README.md#-run-your-first-lab) · [Original readings](CLASSICS.md) · [Coding exercises](EXERCISES.md) · [Project briefs](PROJECTS.md)

## Foundations

### 01 · Tensor fundamentals

[Notebook 01](docs/notebooks/01.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/01) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/01)

[Instrument a motor test](workshops/01.md) · [Start the workshop](https://dmoliveira.github.io/pytorch-atlas/#lesson/shapes/workshop)

| Lesson | Interactive figure | Python experiment | Fix a bug | Workshop |
| --- | --- | --- | --- | --- |
| [Read a tensor like a table](https://dmoliveira.github.io/pytorch-atlas/#lesson/shapes)<br>[Notes](chapters/01/shapes.md) · [Lab](docs/labs/shapes.py) | [Move a single reading](https://dmoliveira.github.io/pytorch-atlas/#lesson/shapes/figure) | [Test a calibration change](https://dmoliveira.github.io/pytorch-atlas/#lesson/shapes/experiment) | [The second thermometer changes the first](https://dmoliveira.github.io/pytorch-atlas/#lesson/shapes/debug) | [Estimate a motor’s temperature over irregular intervals](https://dmoliveira.github.io/pytorch-atlas/#lesson/shapes/workshop) |
| [Views, strides and memory](https://dmoliveira.github.io/pytorch-atlas/#lesson/strides)<br>[Notes](chapters/01/strides.md) · [Lab](docs/labs/strides.py) | [Find a crop inside its parent](https://dmoliveira.github.io/pytorch-atlas/#lesson/strides/figure) | [Catch a copy that never happened](https://dmoliveira.github.io/pytorch-atlas/#lesson/strides/experiment) | [A crop changes the stored image](https://dmoliveira.github.io/pytorch-atlas/#lesson/strides/debug) | [Build overlapping windows without copying a signal](https://dmoliveira.github.io/pytorch-atlas/#lesson/strides/workshop) |
| [Broadcast without a loop](https://dmoliveira.github.io/pytorch-atlas/#lesson/broadcast)<br>[Notes](chapters/01/broadcast.md) · [Lab](docs/labs/broadcast.py) | [Detect an offset on the wrong axis](https://dmoliveira.github.io/pytorch-atlas/#lesson/broadcast/figure) | [Find a silent error in a square batch](https://dmoliveira.github.io/pytorch-atlas/#lesson/broadcast/experiment) | [A square batch hides the wrong axis](https://dmoliveira.github.io/pytorch-atlas/#lesson/broadcast/debug) | [Calibrate a batch of motors without mixing channels](https://dmoliveira.github.io/pytorch-atlas/#lesson/broadcast/workshop) |
| [Build a linear layer by hand](https://dmoliveira.github.io/pytorch-atlas/#lesson/matmul)<br>[Notes](chapters/01/matmul.md) · [Lab](docs/labs/matmul.py) | [Find the slower workstation](https://dmoliveira.github.io/pytorch-atlas/#lesson/matmul/figure) | [Recover the weights by probing a layer](https://dmoliveira.github.io/pytorch-atlas/#lesson/matmul/experiment) | [Two output neurons trade coefficients](https://dmoliveira.github.io/pytorch-atlas/#lesson/matmul/debug) | [Combine calibration and scoring in one linear layer](https://dmoliveira.github.io/pytorch-atlas/#lesson/matmul/workshop) |

### 02 · Gradients & optimization

[Notebook 02](docs/notebooks/02.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/02) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/02)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Trace a derivative](https://dmoliveira.github.io/pytorch-atlas/#lesson/autograd)<br>[Notes](chapters/02/autograd.md) · [Lab](docs/labs/autograd.py) | [Separate a loss from its slope](https://dmoliveira.github.io/pytorch-atlas/#lesson/autograd/figure) | [Follow one parameter down two paths](https://dmoliveira.github.io/pytorch-atlas/#lesson/autograd/experiment) | [A display value breaks a derivative](https://dmoliveira.github.io/pytorch-atlas/#lesson/autograd/debug) |
| [Choose a learning rate](https://dmoliveira.github.io/pytorch-atlas/#lesson/descent)<br>[Notes](chapters/02/descent.md) · [Lab](docs/labs/descent.py) | [Watch the sign of the error](https://dmoliveira.github.io/pytorch-atlas/#lesson/descent/figure) | [Give two parameters different curvatures](https://dmoliveira.github.io/pytorch-atlas/#lesson/descent/experiment) | [A step increases the distance](https://dmoliveira.github.io/pytorch-atlas/#lesson/descent/debug) |
| [Accumulate small batches](https://dmoliveira.github.io/pytorch-atlas/#lesson/accumulate)<br>[Notes](chapters/02/accumulate.md) · [Lab](docs/labs/accumulate.py) | [Test the weight of the last example](https://dmoliveira.github.io/pytorch-atlas/#lesson/accumulate/figure) | [Count valid tokens in padded sentences](https://dmoliveira.github.io/pytorch-atlas/#lesson/accumulate/experiment) | [A small microbatch gets half the vote](https://dmoliveira.github.io/pytorch-atlas/#lesson/accumulate/debug) |
| [Keep softmax finite](https://dmoliveira.github.io/pytorch-atlas/#lesson/stability)<br>[Notes](chapters/02/stability.md) · [Lab](docs/labs/stability.py) | [Raise a single logit](https://dmoliveira.github.io/pytorch-atlas/#lesson/stability/figure) | [Make the probability underflow on purpose](https://dmoliveira.github.io/pytorch-atlas/#lesson/stability/experiment) | [The smaller logit vanishes](https://dmoliveira.github.io/pytorch-atlas/#lesson/stability/debug) |

### 03 · Data pipelines

[Notebook 03](docs/notebooks/03.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/03) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/03)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Read CSV and Parquet](https://dmoliveira.github.io/pytorch-atlas/#lesson/tables)<br>[Notes](chapters/03/tables.md) · [Lab](docs/labs/tables.py) | [Decide which records survive](https://dmoliveira.github.io/pytorch-atlas/#lesson/tables/figure) | [Repair a shuffled label file](https://dmoliveira.github.io/pytorch-atlas/#lesson/tables/experiment) | [The join lost a leading zero](https://dmoliveira.github.io/pytorch-atlas/#lesson/tables/debug) |
| [Prevent leakage](https://dmoliveira.github.io/pytorch-atlas/#lesson/splits)<br>[Notes](chapters/03/splits.md) · [Lab](docs/labs/splits.py) | [Let a held-out value leak into the fit](https://dmoliveira.github.io/pytorch-atlas/#lesson/splits/figure) | [Change the split while keeping the classifier fixed](https://dmoliveira.github.io/pytorch-atlas/#lesson/splits/experiment) | [A future row rescales history](https://dmoliveira.github.io/pytorch-atlas/#lesson/splits/debug) |
| [Collate variable sequences](https://dmoliveira.github.io/pytorch-atlas/#lesson/batches)<br>[Notes](chapters/03/batches.md) · [Lab](docs/labs/batches.py) | [Make padding visible](https://dmoliveira.github.io/pytorch-atlas/#lesson/batches/figure) | [Keep a real zero and an empty row](https://dmoliveira.github.io/pytorch-atlas/#lesson/batches/experiment) | [A valid zero disappears](https://dmoliveira.github.io/pytorch-atlas/#lesson/batches/debug) |
| [Stream without duplicates](https://dmoliveira.github.io/pytorch-atlas/#lesson/streams)<br>[Notes](chapters/03/streams.md) · [Lab](docs/labs/streams.py) | [Find the readers with extra work](https://dmoliveira.github.io/pytorch-atlas/#lesson/streams/figure) | [Reproduce an invisible duplicate](https://dmoliveira.github.io/pytorch-atlas/#lesson/streams/experiment) | [Every worker reads the same log](https://dmoliveira.github.io/pytorch-atlas/#lesson/streams/debug) |

### 04 · Neural networks

[Notebook 04](docs/notebooks/04.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/04) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/04)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Fit a calibration line](https://dmoliveira.github.io/pytorch-atlas/#lesson/regression)<br>[Notes](chapters/04/regression.md) · [Lab](docs/labs/regression.py) | [Move the slope off its optimum](https://dmoliveira.github.io/pytorch-atlas/#lesson/regression/figure) | [Expose the effect of a bad reference](https://dmoliveira.github.io/pytorch-atlas/#lesson/regression/experiment) | [Perfect predictions with a nonzero loss](https://dmoliveira.github.io/pytorch-atlas/#lesson/regression/debug) |
| [Learn the XOR boundary](https://dmoliveira.github.io/pytorch-atlas/#lesson/nonlinear)<br>[Notes](chapters/04/nonlinear.md) · [Lab](docs/labs/nonlinear.py) | [Build a peak out of two straight ramps](https://dmoliveira.github.io/pytorch-atlas/#lesson/nonlinear/figure) | [Build a second exact solution](https://dmoliveira.github.io/pytorch-atlas/#lesson/nonlinear/experiment) | [Stacking linear maps misses the middle](https://dmoliveira.github.io/pytorch-atlas/#lesson/nonlinear/debug) |
| [Separate training from inference](https://dmoliveira.github.io/pytorch-atlas/#lesson/modes)<br>[Notes](chapters/04/modes.md) · [Lab](docs/labs/modes.py) | [Keep the dropout expectation steady](https://dmoliveira.github.io/pytorch-atlas/#lesson/modes/figure) | [Differentiate through an evaluation model](https://dmoliveira.github.io/pytorch-atlas/#lesson/modes/experiment) | [Validation drops the entire vector](https://dmoliveira.github.io/pytorch-atlas/#lesson/modes/debug) |
| [Restore model state](https://dmoliveira.github.io/pytorch-atlas/#lesson/checkpoints)<br>[Notes](chapters/04/checkpoints.md) · [Lab](docs/labs/checkpoints.py) | [Swap two feature columns](https://dmoliveira.github.io/pytorch-atlas/#lesson/checkpoints/figure) | [Catch a moving best checkpoint](https://dmoliveira.github.io/pytorch-atlas/#lesson/checkpoints/experiment) | [The best checkpoint keeps moving](https://dmoliveira.github.io/pytorch-atlas/#lesson/checkpoints/debug) |

## Applied

### 05 · Prediction & decision trees

[Notebook 05](docs/notebooks/05.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/05) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/05)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Beat a constant predictor](https://dmoliveira.github.io/pytorch-atlas/#lesson/baseline)<br>[Notes](chapters/05/baseline.md) · [Lab](docs/labs/baseline.py) | [Stretch the slowest journey](https://dmoliveira.github.io/pytorch-atlas/#lesson/baseline/figure) | [Compare against a stronger constant](https://dmoliveira.github.io/pytorch-atlas/#lesson/baseline/experiment) | [A few expensive orders move every prediction](https://dmoliveira.github.io/pytorch-atlas/#lesson/baseline/debug) |
| [Compare trees with a neural net](https://dmoliveira.github.io/pytorch-atlas/#lesson/trees)<br>[Notes](chapters/05/trees.md) · [Lab](docs/labs/trees.py) | [Zoom in on the size cutoff](https://dmoliveira.github.io/pytorch-atlas/#lesson/trees/figure) | [Move the same errors into different test sets](https://dmoliveira.github.io/pytorch-atlas/#lesson/trees/experiment) | [The baselines see different test rows](https://dmoliveira.github.io/pytorch-atlas/#lesson/trees/debug) |
| [Price a false alarm](https://dmoliveira.github.io/pytorch-atlas/#lesson/threshold)<br>[Notes](chapters/05/threshold.md) · [Lab](docs/labs/threshold.py) | [Trade false alarms for missed defects](https://dmoliveira.github.io/pytorch-atlas/#lesson/threshold/figure) | [Discover how ties affect capacity](https://dmoliveira.github.io/pytorch-atlas/#lesson/threshold/experiment) | [The cheaper error receives the larger penalty](https://dmoliveira.github.io/pytorch-atlas/#lesson/threshold/debug) |
| [Detect unusual observations](https://dmoliveira.github.io/pytorch-atlas/#lesson/anomalies)<br>[Notes](chapters/05/anomalies.md) · [Lab](docs/labs/anomalies.py) | [Contaminate the reference window](https://dmoliveira.github.io/pytorch-atlas/#lesson/anomalies/figure) | [Detect a point hidden by the reference mean](https://dmoliveira.github.io/pytorch-atlas/#lesson/anomalies/experiment) | [Negative spikes escape the detector](https://dmoliveira.github.io/pytorch-atlas/#lesson/anomalies/debug) |

### 06 · Computer vision

[Notebook 06](docs/notebooks/06.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/06) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/06)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Find edges with a kernel](https://dmoliveira.github.io/pytorch-atlas/#lesson/kernels)<br>[Notes](chapters/06/kernels.md) · [Lab](docs/labs/edge_filter.py) | [Change the contrast of the edge](https://dmoliveira.github.io/pytorch-atlas/#lesson/kernels/figure) | [Make a border appear out of nowhere](https://dmoliveira.github.io/pytorch-atlas/#lesson/kernels/experiment) | [Edges point the wrong way](https://dmoliveira.github.io/pytorch-atlas/#lesson/kernels/debug) |
| [Train a digit recognizer](https://dmoliveira.github.io/pytorch-atlas/#lesson/digits)<br>[Notes](chapters/06/digits.md) · [Lab](docs/labs/digits.py) | [Count the weights behind a label](https://dmoliveira.github.io/pytorch-atlas/#lesson/digits/figure) | [Test the limits of pooling with one bright pixel](https://dmoliveira.github.io/pytorch-atlas/#lesson/digits/experiment) | [Two labels for three digits](https://dmoliveira.github.io/pytorch-atlas/#lesson/digits/debug) |
| [Score a segmentation mask](https://dmoliveira.github.io/pytorch-atlas/#lesson/segment)<br>[Notes](chapters/06/segment.md) · [Lab](docs/labs/segment.py) | [Slide a defect mask away from the target](https://dmoliveira.github.io/pytorch-atlas/#lesson/segment/figure) | [Change only the averaging rule](https://dmoliveira.github.io/pytorch-atlas/#lesson/segment/experiment) | [A clean background inflates the score](https://dmoliveira.github.io/pytorch-atlas/#lesson/segment/debug) |
| [Freeze a feature extractor](https://dmoliveira.github.io/pytorch-atlas/#lesson/transfer)<br>[Notes](chapters/06/transfer.md) · [Lab](docs/labs/transfer.py) | [Budget a frozen feature cache](https://dmoliveira.github.io/pytorch-atlas/#lesson/transfer/figure) | [Move a buffer without taking a gradient](https://dmoliveira.github.io/pytorch-atlas/#lesson/transfer/experiment) | [The frozen encoder still changes the features](https://dmoliveira.github.io/pytorch-atlas/#lesson/transfer/debug) |

### 07 · Signals & sequences

[Notebook 07](docs/notebooks/07.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/07) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/07)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Read a signal in frequency](https://dmoliveira.github.io/pytorch-atlas/#lesson/spectrum)<br>[Notes](chapters/07/spectrum.md) · [Lab](docs/labs/spectrum.py) | [Pull a tone off its frequency bin](https://dmoliveira.github.io/pytorch-atlas/#lesson/spectrum/figure) | [Create two frequencies that look identical](https://dmoliveira.github.io/pytorch-atlas/#lesson/spectrum/experiment) | [The spectrum reports cycles per sample](https://dmoliveira.github.io/pytorch-atlas/#lesson/spectrum/debug) |
| [Forecast without looking ahead](https://dmoliveira.github.io/pytorch-atlas/#lesson/forecast)<br>[Notes](chapters/07/forecast.md) · [Lab](docs/labs/forecast.py) | [Stop the training clock](https://dmoliveira.github.io/pytorch-atlas/#lesson/forecast/figure) | [Contrast rolling observations with a single issue date](https://dmoliveira.github.io/pytorch-atlas/#lesson/forecast/experiment) | [The target leaks into its own features](https://dmoliveira.github.io/pytorch-atlas/#lesson/forecast/debug) |
| [Carry state through a stream](https://dmoliveira.github.io/pytorch-atlas/#lesson/recurrent)<br>[Notes](chapters/07/recurrent.md) · [Lab](docs/labs/recurrent.py) | [Choose where the sensor restarts](https://dmoliveira.github.io/pytorch-atlas/#lesson/recurrent/figure) | [Break continuity without changing any shapes](https://dmoliveira.github.io/pytorch-atlas/#lesson/recurrent/experiment) | [One customer inherits another customer’s history](https://dmoliveira.github.io/pytorch-atlas/#lesson/recurrent/debug) |
| [Compress and reconstruct](https://dmoliveira.github.io/pytorch-atlas/#lesson/denoise)<br>[Notes](chapters/07/denoise.md) · [Lab](docs/labs/denoise.py) | [Make two sensors share noise](https://dmoliveira.github.io/pytorch-atlas/#lesson/denoise/figure) | [Construct noise that no diagonal projection removes](https://dmoliveira.github.io/pytorch-atlas/#lesson/denoise/experiment) | [The network learns to reproduce the noise](https://dmoliveira.github.io/pytorch-atlas/#lesson/denoise/debug) |

### 08 · Recommender systems

[Notebook 08](docs/notebooks/08.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/08) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/08)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Train a recommender](https://dmoliveira.github.io/pytorch-atlas/#lesson/factors)<br>[Notes](chapters/08/factors.md) · [Lab](docs/labs/factors.py) | [Move a student through the embedding space](https://dmoliveira.github.io/pytorch-atlas/#lesson/factors/figure) | [Give an unknown item an accidental label](https://dmoliveira.github.io/pytorch-atlas/#lesson/factors/experiment) | [The score table includes cross-user pairs](https://dmoliveira.github.io/pytorch-atlas/#lesson/factors/debug) |
| [Choose a similarity metric](https://dmoliveira.github.io/pytorch-atlas/#lesson/cosine)<br>[Notes](chapters/08/cosine.md) · [Lab](docs/labs/cosine.py) | [Increase magnitude without rotating](https://dmoliveira.github.io/pytorch-atlas/#lesson/cosine/figure) | [Catch a zero vector in the catalog](https://dmoliveira.github.io/pytorch-atlas/#lesson/cosine/experiment) | [A long vector outranks an exact direction](https://dmoliveira.github.io/pytorch-atlas/#lesson/cosine/debug) |
| [Index vectors with FAISS](https://dmoliveira.github.io/pytorch-atlas/#lesson/faiss_search)<br>[Notes](chapters/08/faiss_search.md) · [Lab](docs/labs/faiss_search.py) | [Rotate the tutorial query](https://dmoliveira.github.io/pytorch-atlas/#lesson/faiss_search/figure) | [Reproduce a stale metadata lookup](https://dmoliveira.github.io/pytorch-atlas/#lesson/faiss_search/experiment) | [A deleted row changes the catalog identity](https://dmoliveira.github.io/pytorch-atlas/#lesson/faiss_search/debug) |
| [Evaluate top-k retrieval](https://dmoliveira.github.io/pytorch-atlas/#lesson/ranking)<br>[Notes](chapters/08/ranking.md) · [Lab](docs/labs/ranking.py) | [Make room for another recommendation](https://dmoliveira.github.io/pytorch-atlas/#lesson/ranking/figure) | [Let two users disagree about the average](https://dmoliveira.github.io/pytorch-atlas/#lesson/ranking/experiment) | [Filtering leaves an empty recommendation slot](https://dmoliveira.github.io/pytorch-atlas/#lesson/ranking/debug) |

## Advanced

### 09 · Transformers

[Notebook 09](docs/notebooks/09.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/09) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/09)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Encode text and position](https://dmoliveira.github.io/pytorch-atlas/#lesson/tokens)<br>[Notes](chapters/09/tokens.md) · [Lab](docs/labs/tokens.py) | [Move a word between slots](https://dmoliveira.github.io/pytorch-atlas/#lesson/tokens/figure) | [Count the gradients sent to repeated rows](https://dmoliveira.github.io/pytorch-atlas/#lesson/tokens/experiment) | [Position indices run down the batch](https://dmoliveira.github.io/pytorch-atlas/#lesson/tokens/debug) |
| [Compute attention by hand](https://dmoliveira.github.io/pytorch-atlas/#lesson/attention)<br>[Notes](chapters/09/attention.md) · [Lab](docs/labs/attention.py) | [Reverse the query direction](https://dmoliveira.github.io/pytorch-atlas/#lesson/attention/figure) | [Test causality through a gradient](https://dmoliveira.github.io/pytorch-atlas/#lesson/attention/experiment) | [A masked key still receives probability](https://dmoliveira.github.io/pytorch-atlas/#lesson/attention/debug) |
| [Assemble a transformer block](https://dmoliveira.github.io/pytorch-atlas/#lesson/encoder)<br>[Notes](chapters/09/encoder.md) · [Lab](docs/labs/encoder.py) | [Add copies of a padded row](https://dmoliveira.github.io/pytorch-atlas/#lesson/encoder/figure) | [Add a padding-invariance test](https://dmoliveira.github.io/pytorch-atlas/#lesson/encoder/experiment) | [Padded keys become louder than real words](https://dmoliveira.github.io/pytorch-atlas/#lesson/encoder/debug) |
| [Fine-tune a tiny BERT head](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_bert)<br>[Notes](chapters/09/tiny_bert.md) · [Lab](docs/labs/tiny_bert.py) | [Move the last hidden feature](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_bert/figure) | [Construct two reports that a head cannot separate](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_bert/experiment) | [Padding tokens dominate a pooled feature](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_bert/debug) |

### 10 · GPUs & neural engines

[Notebook 10](docs/notebooks/10.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/10) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/10)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Select CPU, CUDA or MPS](https://dmoliveira.github.io/pytorch-atlas/#lesson/devices)<br>[Notes](chapters/10/devices.md) · [Lab](docs/labs/devices.py) | [Budget the image batch](https://dmoliveira.github.io/pytorch-atlas/#lesson/devices/figure) | [Keep a constant beside the model](https://dmoliveira.github.io/pytorch-atlas/#lesson/devices/experiment) | [Device selection ignores the requested fallback](https://dmoliveira.github.io/pytorch-atlas/#lesson/devices/debug) |
| [Time completed GPU work](https://dmoliveira.github.io/pytorch-atlas/#lesson/timing)<br>[Notes](chapters/10/timing.md) · [Lab](docs/labs/timing.py) | [Choose the timer boundaries](https://dmoliveira.github.io/pytorch-atlas/#lesson/timing/figure) | [Compare two ways of averaging rates](https://dmoliveira.github.io/pytorch-atlas/#lesson/timing/experiment) | [The benchmark clock stops before the work finishes](https://dmoliveira.github.io/pytorch-atlas/#lesson/timing/debug) |
| [Audit mixed precision](https://dmoliveira.github.io/pytorch-atlas/#lesson/precision)<br>[Notes](chapters/10/precision.md) · [Lab](docs/labs/precision.py) | [Inspect rounding at a power of two](https://dmoliveira.github.io/pytorch-atlas/#lesson/precision/figure) | [Collapse two distinct logits into one tie](https://dmoliveira.github.io/pytorch-atlas/#lesson/precision/experiment) | [A finite average becomes infinite](https://dmoliveira.github.io/pytorch-atlas/#lesson/precision/debug) |
| [Route inference through Core ML](https://dmoliveira.github.io/pytorch-atlas/#lesson/coreml)<br>[Notes](chapters/10/coreml.md) · [Lab](docs/labs/coreml.py) | [Amortize model load time](https://dmoliveira.github.io/pytorch-atlas/#lesson/coreml/figure) | [Turn output parity into a decision test](https://dmoliveira.github.io/pytorch-atlas/#lesson/coreml/experiment) | [A converted image has the right size but wrong channels](https://dmoliveira.github.io/pytorch-atlas/#lesson/coreml/debug) |

### 11 · Distributed learning

[Notebook 11](docs/notebooks/11.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/11) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/11)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Partition a shuffled dataset](https://dmoliveira.github.io/pytorch-atlas/#lesson/sampler)<br>[Notes](chapters/11/sampler.md) · [Lab](docs/labs/sampler.py) | [Allocate seven records to equal-length ranks](https://dmoliveira.github.io/pytorch-atlas/#lesson/sampler/figure) | [Separate sampler trimming from batch trimming](https://dmoliveira.github.io/pytorch-atlas/#lesson/sampler/experiment) | [Every replica trains in the same order](https://dmoliveira.github.io/pytorch-atlas/#lesson/sampler/debug) |
| [Shard files across ranks and workers](https://dmoliveira.github.io/pytorch-atlas/#lesson/shards)<br>[Notes](chapters/11/shards.md) · [Lab](docs/labs/shards.py) | [Move the largest shard to a different reader](https://dmoliveira.github.io/pytorch-atlas/#lesson/shards/figure) | [Schedule large files first](https://dmoliveira.github.io/pytorch-atlas/#lesson/shards/experiment) | [Worker zero repeats work on each machine](https://dmoliveira.github.io/pytorch-atlas/#lesson/shards/debug) |
| [Run two real DDP processes](https://dmoliveira.github.io/pytorch-atlas/#lesson/parallel)<br>[Notes](chapters/11/parallel.md) · [Lab](docs/labs/parallel.py) | [Break the equal-batch assumption](https://dmoliveira.github.io/pytorch-atlas/#lesson/parallel/figure) | [Simulate unequal gradient contributions](https://dmoliveira.github.io/pytorch-atlas/#lesson/parallel/experiment) | [An uneven final batch changes the gradient](https://dmoliveira.github.io/pytorch-atlas/#lesson/parallel/debug) |
| [Reduce metrics correctly](https://dmoliveira.github.io/pytorch-atlas/#lesson/metrics)<br>[Notes](chapters/11/metrics.md) · [Lab](docs/labs/metrics.py) | [Combine site reports](https://dmoliveira.github.io/pytorch-atlas/#lesson/metrics/figure) | [Give a rank no positive examples](https://dmoliveira.github.io/pytorch-atlas/#lesson/metrics/experiment) | [A small shard gets half the validation score](https://dmoliveira.github.io/pytorch-atlas/#lesson/metrics/debug) |

### 12 · Experiments & deployment

[Notebook 12](docs/notebooks/12.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/12) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/12)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Run a reproducible sweep](https://dmoliveira.github.io/pytorch-atlas/#lesson/sweep)<br>[Notes](chapters/12/sweep.md) · [Lab](docs/labs/sweep.py) | [Add one difficult initialization](https://dmoliveira.github.io/pytorch-atlas/#lesson/sweep/figure) | [Catch a broken pairing in a results file](https://dmoliveira.github.io/pytorch-atlas/#lesson/sweep/experiment) | [A hyperparameter sweep peeks at the test set](https://dmoliveira.github.io/pytorch-atlas/#lesson/sweep/debug) |
| [Visualize generalization](https://dmoliveira.github.io/pytorch-atlas/#lesson/plots)<br>[Notes](chapters/12/plots.md) · [Lab](docs/labs/plots.py) | [Scrub through training and validation](https://dmoliveira.github.io/pytorch-atlas/#lesson/plots/figure) | [Compare patience with a minimum improvement](https://dmoliveira.github.io/pytorch-atlas/#lesson/plots/experiment) | [The best epoch marker misses its data point](https://dmoliveira.github.io/pytorch-atlas/#lesson/plots/debug) |
| [Bootstrap a paired difference](https://dmoliveira.github.io/pytorch-atlas/#lesson/uncertainty)<br>[Notes](chapters/12/uncertainty.md) · [Lab](docs/labs/uncertainty.py) | [Enumerate the bootstrap draws](https://dmoliveira.github.io/pytorch-atlas/#lesson/uncertainty/figure) | [Enumerate every draw for a tiny dataset](https://dmoliveira.github.io/pytorch-atlas/#lesson/uncertainty/experiment) | [A paired bootstrap loses the pairing](https://dmoliveira.github.io/pytorch-atlas/#lesson/uncertainty/debug) |
| [Test an inference contract](https://dmoliveira.github.io/pytorch-atlas/#lesson/serving)<br>[Notes](chapters/12/serving.md) · [Lab](docs/labs/serving.py) | [Test a distance change in production](https://dmoliveira.github.io/pytorch-atlas/#lesson/serving/figure) | [Enforce units and a count type before conversion](https://dmoliveira.github.io/pytorch-atlas/#lesson/serving/experiment) | [A transposed request passes the shape guard](https://dmoliveira.github.io/pytorch-atlas/#lesson/serving/debug) |

## From scratch

### 13 · Backprop by hand

[Notebook 13](docs/notebooks/13.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/13) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/13)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [A backward engine in plain Python](https://dmoliveira.github.io/pytorch-atlas/#lesson/scalar_graph)<br>[Notes](chapters/13/scalar_graph.md) · [Lab](docs/labs/scalar_graph.py) | [Recover a missing gradient path](https://dmoliveira.github.io/pytorch-atlas/#lesson/scalar_graph/figure) | [Inspect the same graph inside PyTorch](https://dmoliveira.github.io/pytorch-atlas/#lesson/scalar_graph/experiment) | [A shared input loses one gradient](https://dmoliveira.github.io/pytorch-atlas/#lesson/scalar_graph/debug) |
| [Derive a minibatch backward pass](https://dmoliveira.github.io/pytorch-atlas/#lesson/matrix_backward)<br>[Notes](chapters/13/matrix_backward.md) · [Lab](docs/labs/matrix_backward.py) | [Change the second label](https://dmoliveira.github.io/pytorch-atlas/#lesson/matrix_backward/figure) | [Isolate saturation before matrix multiplication](https://dmoliveira.github.io/pytorch-atlas/#lesson/matrix_backward/experiment) | [One bias receives the wrong examples](https://dmoliveira.github.io/pytorch-atlas/#lesson/matrix_backward/debug) |
| [Catch a missing factor with a gradient check](https://dmoliveira.github.io/pytorch-atlas/#lesson/check_gradient)<br>[Notes](chapters/13/check_gradient.md) · [Lab](docs/labs/check_gradient.py) | [Shrink a numerical probe](https://dmoliveira.github.io/pytorch-atlas/#lesson/check_gradient/figure) | [Construct a direction that hides a bug](https://dmoliveira.github.io/pytorch-atlas/#lesson/check_gradient/experiment) | [A step disappears in floating point](https://dmoliveira.github.io/pytorch-atlas/#lesson/check_gradient/debug) |
| [Train XOR without autograd](https://dmoliveira.github.io/pytorch-atlas/#lesson/hand_mlp)<br>[Notes](chapters/13/hand_mlp.md) · [Lab](docs/labs/hand_mlp.py) | [Turn a hidden XOR feature into decisions](https://dmoliveira.github.io/pytorch-atlas/#lesson/hand_mlp/figure) | [Test why hidden weights can get a zero gradient](https://dmoliveira.github.io/pytorch-atlas/#lesson/hand_mlp/experiment) | [A saturated hidden unit passes too much gradient](https://dmoliveira.github.io/pytorch-atlas/#lesson/hand_mlp/debug) |

### 14 · Character models

[Notebook 14](docs/notebooks/14.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/14) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/14)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [A name generator you can audit](https://dmoliveira.github.io/pytorch-atlas/#lesson/bigrams)<br>[Notes](chapters/14/bigrams.md) · [Lab](docs/labs/bigrams.py) | [Read the next-character distribution](https://dmoliveira.github.io/pytorch-atlas/#lesson/bigrams/figure) | [Erase the initial history and verify the consequence](https://dmoliveira.github.io/pytorch-atlas/#lesson/bigrams/experiment) | [Two names create a fictional transition](https://dmoliveira.github.io/pytorch-atlas/#lesson/bigrams/debug) |
| [What does an unseen pair cost?](https://dmoliveira.github.io/pytorch-atlas/#lesson/smoothing)<br>[Notes](chapters/14/smoothing.md) · [Lab](docs/labs/smoothing.py) | [Give an unseen letter a chance](https://dmoliveira.github.io/pytorch-atlas/#lesson/smoothing/figure) | [Compare two ways to reserve probability mass](https://dmoliveira.github.io/pytorch-atlas/#lesson/smoothing/experiment) | [Adding one creates too much probability](https://dmoliveira.github.io/pytorch-atlas/#lesson/smoothing/debug) |
| [Turn a count table into a neural layer](https://dmoliveira.github.io/pytorch-atlas/#lesson/table_logits)<br>[Notes](chapters/14/table_logits.md) · [Lab](docs/labs/table_logits.py) | [Find the zero of a likelihood gradient](https://dmoliveira.github.io/pytorch-atlas/#lesson/table_logits/figure) | [Shift only one row and watch the gradient](https://dmoliveira.github.io/pytorch-atlas/#lesson/table_logits/experiment) | [The fitted transition table becomes too sharp](https://dmoliveira.github.io/pytorch-atlas/#lesson/table_logits/debug) |
| [Make a neural language model remember](https://dmoliveira.github.io/pytorch-atlas/#lesson/context_mlp)<br>[Notes](chapters/14/context_mlp.md) · [Lab](docs/labs/context_mlp.py) | [Split two histories with a longer context](https://dmoliveira.github.io/pytorch-atlas/#lesson/context_mlp/figure) | [Show how pooling can erase order again](https://dmoliveira.github.io/pytorch-atlas/#lesson/context_mlp/experiment) | [Two word orders become indistinguishable](https://dmoliveira.github.io/pytorch-atlas/#lesson/context_mlp/debug) |

### 15 · A pocket GPT

[Notebook 15](docs/notebooks/15.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/15) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/15)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Build a reversible byte-pair tokenizer](https://dmoliveira.github.io/pytorch-atlas/#lesson/byte_pairs)<br>[Notes](chapters/15/byte_pairs.md) · [Lab](docs/labs/byte_pairs.py) | [Rebuild banana after every merge](https://dmoliveira.github.io/pytorch-atlas/#lesson/byte_pairs/figure) | [Make a merge cross a character boundary](https://dmoliveira.github.io/pytorch-atlas/#lesson/byte_pairs/experiment) | [A merge skips the second occurrence](https://dmoliveira.github.io/pytorch-atlas/#lesson/byte_pairs/debug) |
| [Split, mask and reunite attention heads](https://dmoliveira.github.io/pytorch-atlas/#lesson/split_heads)<br>[Notes](chapters/15/split_heads.md) · [Lab](docs/labs/split_heads.py) | [Change one value in the second head](https://dmoliveira.github.io/pytorch-atlas/#lesson/split_heads/figure) | [Write an incorrect reshape that passes a shape test](https://dmoliveira.github.io/pytorch-atlas/#lesson/split_heads/experiment) | [A reshape mixes time and heads](https://dmoliveira.github.io/pytorch-atlas/#lesson/split_heads/debug) |
| [Train a pocket GPT to copy a bit](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt)<br>[Notes](chapters/15/tiny_gpt.md) · [Lab](docs/labs/tiny_gpt.py) | [Find the loss floor of a perfect copier](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt/figure) | [Certify the information limit by counting prefixes](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt/experiment) | [A copy task trains on the visible input](https://dmoliveira.github.io/pytorch-atlas/#lesson/tiny_gpt/debug) |
| [Sample with temperature and top-k](https://dmoliveira.github.io/pytorch-atlas/#lesson/decode)<br>[Notes](chapters/15/decode.md) · [Lab](docs/labs/decode.py) | [Cool the next-token distribution](https://dmoliveira.github.io/pytorch-atlas/#lesson/decode/figure) | [Prove a decoding bug with a two-token shortlist](https://dmoliveira.github.io/pytorch-atlas/#lesson/decode/experiment) | [A top-two sampler never produces the runner-up](https://dmoliveira.github.io/pytorch-atlas/#lesson/decode/debug) |

### 16 · Training diagnostics

[Notebook 16](docs/notebooks/16.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/16) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/16)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Overfit eight examples on purpose](https://dmoliveira.github.io/pytorch-atlas/#lesson/one_batch)<br>[Notes](chapters/16/one_batch.md) · [Lab](docs/labs/one_batch.py) | [Count irreconcilable labels](https://dmoliveira.github.io/pytorch-atlas/#lesson/one_batch/figure) | [Detect collisions introduced by a transform](https://dmoliveira.github.io/pytorch-atlas/#lesson/one_batch/experiment) | [Identical inputs carry conflicting labels](https://dmoliveira.github.io/pytorch-atlas/#lesson/one_batch/debug) |
| [Watch a signal cross twenty layers](https://dmoliveira.github.io/pytorch-atlas/#lesson/init_depth)<br>[Notes](chapters/16/init_depth.md) · [Lab](docs/labs/init_depth.py) | [Pass a signal through ten ReLU layers](https://dmoliveira.github.io/pytorch-atlas/#lesson/init_depth/figure) | [Break the scaling law with a bias](https://dmoliveira.github.io/pytorch-atlas/#lesson/init_depth/experiment) | [ReLU halves the signal at every layer](https://dmoliveira.github.io/pytorch-atlas/#lesson/init_depth/debug) |
| [Identify who shares a normalization statistic](https://dmoliveira.github.io/pytorch-atlas/#lesson/norm_axes)<br>[Notes](chapters/16/norm_axes.md) · [Lab](docs/labs/norm_axes.py) | [Change only a neighbor in the batch](https://dmoliveira.github.io/pytorch-atlas/#lesson/norm_axes/figure) | [Test whether a future token leaks through normalization](https://dmoliveira.github.io/pytorch-atlas/#lesson/norm_axes/experiment) | [The first example depends on its neighbor](https://dmoliveira.github.io/pytorch-atlas/#lesson/norm_axes/debug) |
| [Separate weight decay from the gradient](https://dmoliveira.github.io/pytorch-atlas/#lesson/adam_decay)<br>[Notes](chapters/16/adam_decay.md) · [Lab](docs/labs/adam_decay.py) | [Distinguish two kinds of shrinkage](https://dmoliveira.github.io/pytorch-atlas/#lesson/adam_decay/figure) | [Measure decay over an entire schedule](https://dmoliveira.github.io/pytorch-atlas/#lesson/adam_decay/experiment) | [Adaptive scaling erases the intended shrinkage](https://dmoliveira.github.io/pytorch-atlas/#lesson/adam_decay/debug) |

## Classical ML

### 17 · Decision boundaries

[Notebook 17](docs/notebooks/17.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/17) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/17)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Classify Fisher’s iris flowers](https://dmoliveira.github.io/pytorch-atlas/#lesson/iris_neighbors)<br>[Notes](chapters/17/iris_neighbors.md) · [Lab](docs/labs/iris_neighbors.py) | [Change the nearest specimen](https://dmoliveira.github.io/pytorch-atlas/#lesson/iris_neighbors/figure) | [Build different error sets with identical reports](https://dmoliveira.github.io/pytorch-atlas/#lesson/iris_neighbors/experiment) | [Petal millimeters dominate sepal centimeters](https://dmoliveira.github.io/pytorch-atlas/#lesson/iris_neighbors/debug) |
| [Learn a line one mistake at a time](https://dmoliveira.github.io/pytorch-atlas/#lesson/perceptron)<br>[Notes](chapters/17/perceptron.md) · [Lab](docs/labs/perceptron.py) | [Replay each perceptron mistake](https://dmoliveira.github.io/pytorch-atlas/#lesson/perceptron/figure) | [Build a separable problem that needs more than one pass](https://dmoliveira.github.io/pytorch-atlas/#lesson/perceptron/experiment) | [A negative example moves the boundary toward itself](https://dmoliveira.github.io/pytorch-atlas/#lesson/perceptron/debug) |
| [Meet the support vectors](https://dmoliveira.github.io/pytorch-atlas/#lesson/margins)<br>[Notes](chapters/17/margins.md) · [Lab](docs/labs/margins.py) | [Cross the boundary before clearing the margin](https://dmoliveira.github.io/pytorch-atlas/#lesson/margins/figure) | [Scale a separator after fitting](https://dmoliveira.github.io/pytorch-atlas/#lesson/margins/experiment) | [The same separating line appears farther away](https://dmoliveira.github.io/pytorch-atlas/#lesson/margins/debug) |
| [Unroll a circle with a feature map](https://dmoliveira.github.io/pytorch-atlas/#lesson/kernel_map)<br>[Notes](chapters/17/kernel_map.md) · [Lab](docs/labs/kernel_map.py) | [Cancel two lifted coordinates](https://dmoliveira.github.io/pytorch-atlas/#lesson/kernel_map/figure) | [Discover a distinction the map erases](https://dmoliveira.github.io/pytorch-atlas/#lesson/kernel_map/experiment) | [A diagonal point crosses the wrong circle](https://dmoliveira.github.io/pytorch-atlas/#lesson/kernel_map/debug) |

### 18 · Unsupervised structure

[Notebook 18](docs/notebooks/18.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/18) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/18)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Compress handwritten digits with SVD](https://dmoliveira.github.io/pytorch-atlas/#lesson/pca)<br>[Notes](chapters/18/pca.md) · [Lab](docs/labs/pca.py) | [Rotate a one-dimensional reconstruction](https://dmoliveira.github.io/pytorch-atlas/#lesson/pca/figure) | [Hide the label in the smallest component](https://dmoliveira.github.io/pytorch-atlas/#lesson/pca/experiment) | [Reconstruction forgets the average image](https://dmoliveira.github.io/pytorch-atlas/#lesson/pca/debug) |
| [Track the two halves of k-means](https://dmoliveira.github.io/pytorch-atlas/#lesson/lloyd)<br>[Notes](chapters/18/lloyd.md) · [Lab](docs/labs/lloyd.py) | [Alternate assignment and movement](https://dmoliveira.github.io/pytorch-atlas/#lesson/lloyd/figure) | [Exhibit two stable answers for the same addresses](https://dmoliveira.github.io/pytorch-atlas/#lesson/lloyd/experiment) | [A centroid stops at an observed sample](https://dmoliveira.github.io/pytorch-atlas/#lesson/lloyd/debug) |
| [Give a point two possible homes](https://dmoliveira.github.io/pytorch-atlas/#lesson/gaussian_em)<br>[Notes](chapters/18/gaussian_em.md) · [Lab](docs/labs/gaussian_em.py) | [Balance prior mass and local evidence](https://dmoliveira.github.io/pytorch-atlas/#lesson/gaussian_em/figure) | [Recover a mean from fractional counts](https://dmoliveira.github.io/pytorch-atlas/#lesson/gaussian_em/experiment) | [The rare component gets too much credit](https://dmoliveira.github.io/pytorch-atlas/#lesson/gaussian_em/debug) |
| [Separate two moons with a graph](https://dmoliveira.github.io/pytorch-atlas/#lesson/spectral)<br>[Notes](chapters/18/spectral.md) · [Lab](docs/labs/spectral.py) | [Price a cut through a bridge](https://dmoliveira.github.io/pytorch-atlas/#lesson/spectral/figure) | [Connect the components with one weak edge](https://dmoliveira.github.io/pytorch-atlas/#lesson/spectral/experiment) | [A self-edge steals the only neighbor](https://dmoliveira.github.io/pytorch-atlas/#lesson/spectral/debug) |

### 19 · Trees & ensembles

[Notebook 19](docs/notebooks/19.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/19) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/19)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Choose a split like a tree](https://dmoliveira.github.io/pytorch-atlas/#lesson/cart)<br>[Notes](chapters/19/cart.md) · [Lab](docs/labs/cart.py) | [Move the first split](https://dmoliveira.github.io/pytorch-atlas/#lesson/cart/figure) | [Give an observation extra weight](https://dmoliveira.github.io/pytorch-atlas/#lesson/cart/experiment) | [A tiny pure child dominates split quality](https://dmoliveira.github.io/pytorch-atlas/#lesson/cart/debug) |
| [Predict with the trees that missed a row](https://dmoliveira.github.io/pytorch-atlas/#lesson/bagging)<br>[Notes](chapters/19/bagging.md) · [Lab](docs/labs/bagging.py) | [Count out-of-bag votes](https://dmoliveira.github.io/pytorch-atlas/#lesson/bagging/figure) | [Estimate coverage before training any trees](https://dmoliveira.github.io/pytorch-atlas/#lesson/bagging/experiment) | [A tree votes on its own training row](https://dmoliveira.github.io/pytorch-atlas/#lesson/bagging/debug) |
| [Reweight the mistakes of a weak learner](https://dmoliveira.github.io/pytorch-atlas/#lesson/adaboost)<br>[Notes](chapters/19/adaboost.md) · [Lab](docs/labs/adaboost.py) | [Choose a vote for the weak learner](https://dmoliveira.github.io/pytorch-atlas/#lesson/adaboost/figure) | [Weaken the vote deliberately](https://dmoliveira.github.io/pytorch-atlas/#lesson/adaboost/experiment) | [The next weak learner ignores yesterday’s mistake](https://dmoliveira.github.io/pytorch-atlas/#lesson/adaboost/debug) |
| [Fit the errors left by a model](https://dmoliveira.github.io/pytorch-atlas/#lesson/boosting)<br>[Notes](chapters/19/boosting.md) · [Lab](docs/labs/boosting.py) | [Overshoot the residual target](https://dmoliveira.github.io/pytorch-atlas/#lesson/boosting/figure) | [Prove when this correction lowers training loss](https://dmoliveira.github.io/pytorch-atlas/#lesson/boosting/experiment) | [A residual step goes uphill](https://dmoliveira.github.io/pytorch-atlas/#lesson/boosting/debug) |

### 20 · Reliable predictions

[Notebook 20](docs/notebooks/20.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/20) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/20)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Score forecasts that make identical decisions](https://dmoliveira.github.io/pytorch-atlas/#lesson/brier)<br>[Notes](chapters/20/brier.md) · [Lab](docs/labs/brier.py) | [Price an overconfident forecast](https://dmoliveira.github.io/pytorch-atlas/#lesson/brier/figure) | [Compare two calibrated forecasts with different detail](https://dmoliveira.github.io/pytorch-atlas/#lesson/brier/experiment) | [Confidence vanishes after thresholding](https://dmoliveira.github.io/pytorch-atlas/#lesson/brier/debug) |
| [Cool an overconfident classifier](https://dmoliveira.github.io/pytorch-atlas/#lesson/calibration)<br>[Notes](chapters/20/calibration.md) · [Lab](docs/labs/calibration.py) | [Soften reliable and unreliable scores alike](https://dmoliveira.github.io/pytorch-atlas/#lesson/calibration/figure) | [Find a calibration error that temperature cannot fix](https://dmoliveira.github.io/pytorch-atlas/#lesson/calibration/experiment) | [Heating an overconfident model makes it sharper](https://dmoliveira.github.io/pytorch-atlas/#lesson/calibration/debug) |
| [How many alerts will be useful?](https://dmoliveira.github.io/pytorch-atlas/#lesson/prevalence)<br>[Notes](chapters/20/prevalence.md) · [Lab](docs/labs/prevalence.py) | [Change the base rate of defects](https://dmoliveira.github.io/pytorch-atlas/#lesson/prevalence/figure) | [Simulate the variability of small shifts](https://dmoliveira.github.io/pytorch-atlas/#lesson/prevalence/experiment) | [Rare faults overwhelm an alert queue](https://dmoliveira.github.io/pytorch-atlas/#lesson/prevalence/debug) |
| [Build a prediction interval from residuals](https://dmoliveira.github.io/pytorch-atlas/#lesson/conformal)<br>[Notes](chapters/20/conformal.md) · [Lab](docs/labs/conformal.py) | [Run out of calibration ranks](https://dmoliveira.github.io/pytorch-atlas/#lesson/conformal/figure) | [Enumerate the possible held-out ranks](https://dmoliveira.github.io/pytorch-atlas/#lesson/conformal/experiment) | [The interval is one rank too short](https://dmoliveira.github.io/pytorch-atlas/#lesson/conformal/debug) |

## Architectures

### 21 · From LeNet to ViT

[Notebook 21](docs/notebooks/21.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/21) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/21)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Shrink LeNet and shift a digit](https://dmoliveira.github.io/pytorch-atlas/#lesson/lenet)<br>[Notes](chapters/21/lenet.md) · [Lab](docs/labs/lenet.py) | [Shift the stroke one pixel at a time](https://dmoliveira.github.io/pytorch-atlas/#lesson/lenet/figure) | [Separate pooling phase from lost ink](https://dmoliveira.github.io/pytorch-atlas/#lesson/lenet/experiment) | [The flatten operation joins two images](https://dmoliveira.github.io/pytorch-atlas/#lesson/lenet/debug) |
| [Trace the identity path of a residual block](https://dmoliveira.github.io/pytorch-atlas/#lesson/residual)<br>[Notes](chapters/21/residual.md) · [Lab](docs/labs/residual.py) | [Cancel an identity connection](https://dmoliveira.github.io/pytorch-atlas/#lesson/residual/figure) | [Cancel one direction and amplify another](https://dmoliveira.github.io/pytorch-atlas/#lesson/residual/experiment) | [A zero residual blocks the backward signal](https://dmoliveira.github.io/pytorch-atlas/#lesson/residual/debug) |
| [Locate the evidence for a vertical bar](https://dmoliveira.github.io/pytorch-atlas/#lesson/gradcam)<br>[Notes](chapters/21/gradcam.md) · [Lab](docs/labs/gradcam.py) | [Reveal what a positive heat map hides](https://dmoliveira.github.io/pytorch-atlas/#lesson/gradcam/figure) | [Keep negative evidence visible](https://dmoliveira.github.io/pytorch-atlas/#lesson/gradcam/experiment) | [Negative evidence appears as a hot spot](https://dmoliveira.github.io/pytorch-atlas/#lesson/gradcam/debug) |
| [Turn image patches into transformer tokens](https://dmoliveira.github.io/pytorch-atlas/#lesson/patches)<br>[Notes](chapters/21/patches.md) · [Lab](docs/labs/patches.py) | [Read pixels in patch order](https://dmoliveira.github.io/pytorch-atlas/#lesson/patches/figure) | [Expose a patch-order bug with a numbered grid](https://dmoliveira.github.io/pytorch-atlas/#lesson/patches/experiment) | [Patch tokens are thin strips](https://dmoliveira.github.io/pytorch-atlas/#lesson/patches/debug) |

### 22 · Memory & alignment

[Notebook 22](docs/notebooks/22.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/22) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/22)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Follow a gradient through time](https://dmoliveira.github.io/pytorch-atlas/#lesson/through_time)<br>[Notes](chapters/22/through_time.md) · [Lab](docs/labs/through_time.py) | [Run beyond the linear approximation](https://dmoliveira.github.io/pytorch-atlas/#lesson/through_time/figure) | [Separate remembering a value from training through it](https://dmoliveira.github.io/pytorch-atlas/#lesson/through_time/experiment) | [The first event receives no credit](https://dmoliveira.github.io/pytorch-atlas/#lesson/through_time/debug) |
| [Open the gates of an LSTM](https://dmoliveira.github.io/pytorch-atlas/#lesson/lstm_cell)<br>[Notes](chapters/22/lstm_cell.md) · [Lab](docs/labs/lstm_cell.py) | [Expose a hidden memory](https://dmoliveira.github.io/pytorch-atlas/#lesson/lstm_cell/figure) | [Compare memory paths with equal average gates](https://dmoliveira.github.io/pytorch-atlas/#lesson/lstm_cell/experiment) | [A closed output gate erases stored memory](https://dmoliveira.github.io/pytorch-atlas/#lesson/lstm_cell/debug) |
| [Teach an encoder and decoder to reverse a string](https://dmoliveira.github.io/pytorch-atlas/#lesson/seq2seq)<br>[Notes](chapters/22/seq2seq.md) · [Lab](docs/labs/seq2seq.py) | [Replay the same decoder two ways](https://dmoliveira.github.io/pytorch-atlas/#lesson/seq2seq/figure) | [Reproduce error propagation without a neural network](https://dmoliveira.github.io/pytorch-atlas/#lesson/seq2seq/experiment) | [Teacher forcing gives away the answer](https://dmoliveira.github.io/pytorch-atlas/#lesson/seq2seq/debug) |
| [Align a decoder with padded source words](https://dmoliveira.github.io/pytorch-atlas/#lesson/alignment)<br>[Notes](chapters/22/alignment.md) · [Lab](docs/labs/alignment.py) | [Give padding a very large score](https://dmoliveira.github.io/pytorch-atlas/#lesson/alignment/figure) | [Remove the nonlinearity and lose query dependence](https://dmoliveira.github.io/pytorch-atlas/#lesson/alignment/experiment) | [Alignment weights sum along the wrong axis](https://dmoliveira.github.io/pytorch-atlas/#lesson/alignment/debug) |

### 23 · Learning embeddings

[Notebook 23](docs/notebooks/23.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/23) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/23)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Teach a word to predict its neighbors](https://dmoliveira.github.io/pytorch-atlas/#lesson/skipgram)<br>[Notes](chapters/23/skipgram.md) · [Lab](docs/labs/skipgram.py) | [Change what counts as background](https://dmoliveira.github.io/pytorch-atlas/#lesson/skipgram/figure) | [Change the number of negatives for one pair](https://dmoliveira.github.io/pytorch-atlas/#lesson/skipgram/experiment) | [The center word predicts itself](https://dmoliveira.github.io/pytorch-atlas/#lesson/skipgram/debug) |
| [Retrieve passages with two towers](https://dmoliveira.github.io/pytorch-atlas/#lesson/towers)<br>[Notes](chapters/23/towers.md) · [Lab](docs/labs/towers.py) | [Give a second valid passage more weight](https://dmoliveira.github.io/pytorch-atlas/#lesson/towers/figure) | [Give the model two correct passages](https://dmoliveira.github.io/pytorch-atlas/#lesson/towers/experiment) | [A retrieval model returns passage owners](https://dmoliveira.github.io/pytorch-atlas/#lesson/towers/debug) |
| [Rank a saved item above an unseen one](https://dmoliveira.github.io/pytorch-atlas/#lesson/pairwise)<br>[Notes](chapters/23/pairwise.md) · [Lab](docs/labs/pairwise.py) | [Close the ranking gap](https://dmoliveira.github.io/pytorch-atlas/#lesson/pairwise/figure) | [Contrast a score tie with a repeated item](https://dmoliveira.github.io/pytorch-atlas/#lesson/pairwise/experiment) | [The ranking loss rewards a reversal](https://dmoliveira.github.io/pytorch-atlas/#lesson/pairwise/debug) |
| [Find a second view among distractors](https://dmoliveira.github.io/pytorch-atlas/#lesson/contrastive)<br>[Notes](chapters/23/contrastive.md) · [Lab](docs/labs/contrastive.py) | [Separate a positive pair from distractors](https://dmoliveira.github.io/pytorch-atlas/#lesson/contrastive/figure) | [Catch a shuffle that keeps the wrong partners](https://dmoliveira.github.io/pytorch-atlas/#lesson/contrastive/experiment) | [A view chooses itself](https://dmoliveira.github.io/pytorch-atlas/#lesson/contrastive/debug) |

### 24 · Graph networks

[Notebook 24](docs/notebooks/24.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/24) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/24)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Exchange messages on a path](https://dmoliveira.github.io/pytorch-atlas/#lesson/gcn)<br>[Notes](chapters/24/gcn.md) · [Lab](docs/labs/gcn.py) | [Trace every walk on the sensor path](https://dmoliveira.github.io/pytorch-atlas/#lesson/gcn/figure) | [Compare symmetric mixing with a neighborhood mean](https://dmoliveira.github.io/pytorch-atlas/#lesson/gcn/experiment) | [The center node grows with degree](https://dmoliveira.github.io/pytorch-atlas/#lesson/gcn/debug) |
| [Rename the nodes without changing the graph](https://dmoliveira.github.io/pytorch-atlas/#lesson/equivariance)<br>[Notes](chapters/24/equivariance.md) · [Lab](docs/labs/equivariance.py) | [Sort the station file](https://dmoliveira.github.io/pytorch-atlas/#lesson/equivariance/figure) | [Discover a bug that graph pooling can hide](https://dmoliveira.github.io/pytorch-atlas/#lesson/equivariance/experiment) | [New node names change the graph](https://dmoliveira.github.io/pytorch-atlas/#lesson/equivariance/debug) |
| [Let a node weigh its neighbors](https://dmoliveira.github.io/pytorch-atlas/#lesson/gat)<br>[Notes](chapters/24/gat.md) · [Lab](docs/labs/gat.py) | [Mask one weather station](https://dmoliveira.github.io/pytorch-atlas/#lesson/gat/figure) | [Find a limitation of this scoring rule](https://dmoliveira.github.io/pytorch-atlas/#lesson/gat/experiment) | [A disconnected edge steals attention](https://dmoliveira.github.io/pytorch-atlas/#lesson/gat/debug) |
| [Learn from two labeled nodes](https://dmoliveira.github.io/pytorch-atlas/#lesson/node_labels)<br>[Notes](chapters/24/node_labels.md) · [Lab](docs/labs/node_labels.py) | [Trace a labeled receiver’s neighborhood](https://dmoliveira.github.io/pytorch-atlas/#lesson/node_labels/figure) | [Measure which features touch the loss](https://dmoliveira.github.io/pytorch-atlas/#lesson/node_labels/experiment) | [Held-out nodes enter the loss](https://dmoliveira.github.io/pytorch-atlas/#lesson/node_labels/debug) |

## Modern methods

### 25 · Reinforcement learning

[Notebook 25](docs/notebooks/25.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/25) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/25)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [How expensive is exploration?](https://dmoliveira.github.io/pytorch-atlas/#lesson/bandit)<br>[Notes](chapters/25/bandit.md) · [Lab](docs/labs/bandit.py) | [Pay for exploration](https://dmoliveira.github.io/pytorch-atlas/#lesson/bandit/figure) | [Use the shared randomness to compare policies](https://dmoliveira.github.io/pytorch-atlas/#lesson/bandit/experiment) | [An unchosen arm changes the reward estimate](https://dmoliveira.github.io/pytorch-atlas/#lesson/bandit/debug) |
| [Send a reward backward through a grid](https://dmoliveira.github.io/pytorch-atlas/#lesson/bellman)<br>[Notes](chapters/25/bellman.md) · [Lab](docs/labs/bellman.py) | [Watch the exit inform the grid](https://dmoliveira.github.io/pytorch-atlas/#lesson/bellman/figure) | [Find the discount at which a detour wins](https://dmoliveira.github.io/pytorch-atlas/#lesson/bellman/experiment) | [A terminal state pays twice](https://dmoliveira.github.io/pytorch-atlas/#lesson/bellman/debug) |
| [Learn the corridor from experience](https://dmoliveira.github.io/pytorch-atlas/#lesson/q_learning)<br>[Notes](chapters/25/q_learning.md) · [Lab](docs/labs/q_learning.py) | [Walk right again](https://dmoliveira.github.io/pytorch-atlas/#lesson/q_learning/figure) | [Replay one successful trip in opposite orders](https://dmoliveira.github.io/pytorch-atlas/#lesson/q_learning/experiment) | [Exploration contaminates the target](https://dmoliveira.github.io/pytorch-atlas/#lesson/q_learning/debug) |
| [Replace the Q-table with a tiny network](https://dmoliveira.github.io/pytorch-atlas/#lesson/replay)<br>[Notes](chapters/25/replay.md) · [Lab](docs/labs/replay.py) | [Compare the loss with its gradient](https://dmoliveira.github.io/pytorch-atlas/#lesson/replay/figure) | [See which action scores receive a gradient](https://dmoliveira.github.io/pytorch-atlas/#lesson/replay/experiment) | [Replay compares the wrong action values](https://dmoliveira.github.io/pytorch-atlas/#lesson/replay/debug) |

### 26 · Latent generators

[Notebook 26](docs/notebooks/26.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/26) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/26)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Differentiate through a random draw](https://dmoliveira.github.io/pytorch-atlas/#lesson/reparam)<br>[Notes](chapters/26/reparam.md) · [Lab](docs/labs/reparam.py) | [Pair every draw with its reflection](https://dmoliveira.github.io/pytorch-atlas/#lesson/reparam/figure) | [Cancel the noise in one derivative](https://dmoliveira.github.io/pytorch-atlas/#lesson/reparam/experiment) | [A latent sample uses the variance as its scale](https://dmoliveira.github.io/pytorch-atlas/#lesson/reparam/debug) |
| [Generate four-bit patterns with a VAE](https://dmoliveira.github.io/pytorch-atlas/#lesson/vae)<br>[Notes](chapters/26/vae.md) · [Lab](docs/labs/vae.py) | [Corrupt a shared pattern](https://dmoliveira.github.io/pytorch-atlas/#lesson/vae/figure) | [Enumerate every string instead of drawing samples](https://dmoliveira.github.io/pytorch-atlas/#lesson/vae/experiment) | [A larger minibatch changes the KL penalty](https://dmoliveira.github.io/pytorch-atlas/#lesson/vae/debug) |
| [Why change the generator’s objective?](https://dmoliveira.github.io/pytorch-atlas/#lesson/gan_loss)<br>[Notes](chapters/26/gan_loss.md) · [Lab](docs/labs/gan_loss.py) | [Rescue a vanishing generator signal](https://dmoliveira.github.io/pytorch-atlas/#lesson/gan_loss/figure) | [Put a flat function between the score and the generator](https://dmoliveira.github.io/pytorch-atlas/#lesson/gan_loss/experiment) | [A confident critic starves the generator](https://dmoliveira.github.io/pytorch-atlas/#lesson/gan_loss/debug) |
| [Alternate two optimizers in a tiny GAN](https://dmoliveira.github.io/pytorch-atlas/#lesson/adversary)<br>[Notes](chapters/26/adversary.md) · [Lab](docs/labs/adversary.py) | [Move the generator past the data](https://dmoliveira.github.io/pytorch-atlas/#lesson/adversary/figure) | [See why matching means can conceal missing variation](https://dmoliveira.github.io/pytorch-atlas/#lesson/adversary/experiment) | [Freezing the critic also freezes the generator](https://dmoliveira.github.io/pytorch-atlas/#lesson/adversary/debug) |

### 27 · Diffusion models

[Notebook 27](docs/notebooks/27.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/27) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/27)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Jump directly to a noisy timestep](https://dmoliveira.github.io/pytorch-atlas/#lesson/diffuse)<br>[Notes](chapters/27/diffuse.md) · [Lab](docs/labs/diffuse.py) | [Trade retained signal for Gaussian noise](https://dmoliveira.github.io/pytorch-atlas/#lesson/diffuse/figure) | [Preserve a trajectory by combining the actual noise](https://dmoliveira.github.io/pytorch-atlas/#lesson/diffuse/experiment) | [A direct jump forgets earlier noise steps](https://dmoliveira.github.io/pytorch-atlas/#lesson/diffuse/debug) |
| [Derive an exact denoiser for two points](https://dmoliveira.github.io/pytorch-atlas/#lesson/posterior)<br>[Notes](chapters/27/posterior.md) · [Lab](docs/labs/posterior.py) | [Ask the denoiser about an ambiguous reading](https://dmoliveira.github.io/pytorch-atlas/#lesson/posterior/figure) | [Give one source a higher prior probability](https://dmoliveira.github.io/pytorch-atlas/#lesson/posterior/experiment) | [The denoiser jumps to a single endpoint](https://dmoliveira.github.io/pytorch-atlas/#lesson/posterior/debug) |
| [Train a time-conditioned noise predictor](https://dmoliveira.github.io/pytorch-atlas/#lesson/noise_net)<br>[Notes](chapters/27/noise_net.md) · [Lab](docs/labs/noise_net.py) | [Amplify a small prediction error](https://dmoliveira.github.io/pytorch-atlas/#lesson/noise_net/figure) | [Construct a baseline with a known error curve](https://dmoliveira.github.io/pytorch-atlas/#lesson/noise_net/experiment) | [Every timestep uses the first noise level](https://dmoliveira.github.io/pytorch-atlas/#lesson/noise_net/debug) |
| [Run a deterministic reverse trajectory](https://dmoliveira.github.io/pytorch-atlas/#lesson/ddim)<br>[Notes](chapters/27/ddim.md) · [Lab](docs/labs/ddim.py) | [Take two steps back to clean data](https://dmoliveira.github.io/pytorch-atlas/#lesson/ddim/figure) | [Prove a symmetry of the reverse step](https://dmoliveira.github.io/pytorch-atlas/#lesson/ddim/experiment) | [A skipped step still uses the current noise level](https://dmoliveira.github.io/pytorch-atlas/#lesson/ddim/debug) |

### 28 · Efficient inference

[Notebook 28](docs/notebooks/28.ipynb) · [Coding exercise](https://dmoliveira.github.io/pytorch-atlas/#exercise/28) · [Module review](https://dmoliveira.github.io/pytorch-atlas/#practice/28)

| Lesson | Interactive figure | Python experiment | Fix a bug |
| --- | --- | --- | --- |
| [Teach a student with soft targets](https://dmoliveira.github.io/pytorch-atlas/#lesson/distill)<br>[Notes](chapters/28/distill.md) · [Lab](docs/labs/distill.py) | [Reveal a teacher’s second choice](https://dmoliveira.github.io/pytorch-atlas/#lesson/distill/figure) | [Isolate a correction that hard labels cannot specify](https://dmoliveira.github.io/pytorch-atlas/#lesson/distill/experiment) | [Distillation transfers only the winning class](https://dmoliveira.github.io/pytorch-atlas/#lesson/distill/debug) |
| [Train and merge a low-rank adapter](https://dmoliveira.github.io/pytorch-atlas/#lesson/lora)<br>[Notes](chapters/28/lora.md) · [Lab](docs/labs/lora.py) | [Find the adapter break-even rank](https://dmoliveira.github.io/pytorch-atlas/#lesson/lora/figure) | [Measure an error that more training cannot remove](https://dmoliveira.github.io/pytorch-atlas/#lesson/lora/experiment) | [A merged adapter changes the prediction](https://dmoliveira.github.io/pytorch-atlas/#lesson/lora/debug) |
| [Spend an integer scale on each channel](https://dmoliveira.github.io/pytorch-atlas/#lesson/int8)<br>[Notes](chapters/28/int8.md) · [Lab](docs/labs/int8.py) | [Let an outlier set the scale](https://dmoliveira.github.io/pytorch-atlas/#lesson/int8/figure) | [Show that the inputs control the output error](https://dmoliveira.github.io/pytorch-atlas/#lesson/int8/experiment) | [One outlier wipes out a whole channel](https://dmoliveira.github.io/pytorch-atlas/#lesson/int8/debug) |
| [Cache keys and values without changing the answer](https://dmoliveira.github.io/pytorch-atlas/#lesson/kv_cache)<br>[Notes](chapters/28/kv_cache.md) · [Lab](docs/labs/kv_cache.py) | [Append queries to an existing cache](https://dmoliveira.github.io/pytorch-atlas/#lesson/kv_cache/figure) | [Decode two new queries in the same call](https://dmoliveira.github.io/pytorch-atlas/#lesson/kv_cache/experiment) | [Streaming attention forgets the prefix](https://dmoliveira.github.io/pytorch-atlas/#lesson/kv_cache/debug) |
