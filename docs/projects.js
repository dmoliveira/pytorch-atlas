// Two semester projects per year. The prerequisites link back to runnable lab files.
export const projects = [
  [
    "Calibrate a sensor",
    "regression autograd plots",
    "Estimate distance from a noisy voltage. Generate paired measurements at three temperatures and reserve one temperature for the final test.",
    "Derive the gradient on paper. Compare a median predictor, a line and a two-layer network. Plot signed error by temperature and diagnose saturation.",
    "Submit a calibration plot, a table of test MAE in meters and a test for an out-of-range input. Explain which parameters have physical units.",
  ],
  [
    "Build a reliable input pipeline",
    "tables batches streams",
    "Create an event log with duplicate IDs, missing readings and bursts of records. Define which rows belong to the same device.",
    "Convert CSV to partitioned Parquet. Split by device, fit preprocessing on training rows, then compare a single reader to two workers. Verify record coverage before timing.",
    "Report startup time, warm examples per second and peak memory. Include a test that catches both repeated and omitted IDs.",
  ],
  [
    "Design a visual inspector",
    "kernels digits segment transfer",
    "Investigate how a change in contrast or a one-pixel shift affects a digit reader. Keep a clean test split aside until the design is fixed.",
    "Compare a linear baseline, a CNN and a frozen probe. Try augmentation on training only. Audit errors by digit and perturbation strength.",
    "Publish a confusion matrix, examples of three failure modes and an ablation with equal update budgets. Explain the limits of the synthetic shift.",
  ],
  [
    "Forecast a machine signal",
    "spectrum forecast recurrent anomalies",
    "Simulate a periodic load with noise, drift and occasional spikes. Select a forecast horizon and document what is observed at prediction time.",
    "Evaluate persistence, a linear lag model and a GRU at rolling origins. Tune a residual alarm on a validation interval. Quantify the cost of a missed spike.",
    "Provide the timeline, forecast MAE by horizon, alert precision and recall, and a test showing future rows cannot alter earlier features.",
  ],
  [
    "Recommend a reading list",
    "factors cosine faiss_search ranking",
    "Build a small catalog with categories and timestamped reading events. Reserve the last interaction per eligible reader and remove seen items.",
    "Compare popularity, learned factors and content vectors. Verify a flat FAISS index against matrix multiplication. Evaluate new readers separately.",
    "Submit recall at 10, reciprocal rank, catalog coverage, warm query latency and five manually examined rankings. Label synthetic interactions.",
  ],
  [
    "Train a miniature language model",
    "tokens attention encoder tiny_bert",
    "Generate strings from a finite grammar. Train a decoder to predict the next symbol. Hold out entire templates to measure compositional generalization.",
    "First count bigrams. Add a causal transformer with shifted labels and a padding-aware loss. Change a suffix and test that earlier logits do not move.",
    "Report token-weighted validation loss, perplexity and a mask ablation. Include a memory estimate as sequence length doubles and annotate three invalid generations.",
  ],
  [
    "Scale one training job",
    "timing precision sampler parallel metrics",
    "Pick a previous model. Establish single-process quality and wall time, then repeat with two Gloo processes. Add a GPU comparison if available.",
    "Hold global batch size and optimizer updates fixed. Measure reading, transfer, computation and synchronization. Check rank coverage and compare one update numerically.",
    "Submit speedup, parallel efficiency, validation differences and a bottleneck analysis. Include a diagram of one batch and the commands to reproduce it.",
  ],
  [
    "Defend a deployment decision",
    "trees coreml sweep plots uncertainty serving",
    "Choose a past project and set an accuracy floor, memory limit and latency target before selecting a model. Write a small failure policy.",
    "Run a paired sweep. Reserve a new test set. Compare the reference and exported predictions, measure warm and cold latency, then inject invalid inputs and distribution shift.",
    "Deliver a model card, paired uncertainty interval, p50 and p95 timings, a rollback rule and reproducible demo. Ask a peer to rerun the project and record discrepancies.",
  ],
];
