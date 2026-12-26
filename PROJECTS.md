# Eight semesters of project work

The [project briefs](https://dmoliveira.github.io/pytorch-atlas/#projects) give starting data, a baseline and review criteria. This is a suggested sequence for a student club, independent study or a supervised course. The short lessons teach the tools. The projects supply the longer investigations. Each team should find its own additional readings and choose a question that has an uncertain answer.

| Year | First semester | Second semester | Mathematical background to build |
| --- | --- | --- | --- |
| 1 | Sensor calibration | Reliable data ingestion | Vectors, calculus, sampling and complexity |
| 2 | Visual inspection | Forecasts and alarms | Linear algebra, convolution and probability |
| 3 | Retrieval and ranking | A miniature language model | Optimization, information theory and numerical stability |
| 4 | Distributed scaling | Deployment defense | Concurrency, profiling and statistical inference |

## A 12-week cycle for each brief

| Weeks | Work | Review checkpoint |
| --- | --- | --- |
| 1–2 | Run the linked labs. Explain a tensor shape, metric and failure case without notes. | A partner changes an input and asks for a prediction. |
| 3–4 | Pick a dataset with permission to use it. Document the unit of observation, split boundary, missingness and failure costs. | Inspect five raw cases. Write one test for leakage. |
| 5–6 | Build a simple baseline. Define a budget, primary metric and minimum useful improvement. | Freeze the test set. Share the baseline command and validation results. |
| 7–8 | Change one variable per run. Repeat paired seeds and plot quality versus resource use. | Explain an unexpected result. Show one unsuccessful run. |
| 9–10 | Evaluate a shift, rare group or broken input. Profile the slowest step. | Write a limitation and reproduce the main result on a second checkout. |
| 11 | Freeze decisions and evaluate once on the reserved test set. | Ask a peer to verify one claim using the run log. |
| 12 | Present a five-minute demo and a two-page report. | Apply the rubric and publish a corrected version with a changelog. |

## Experiment log

Copy this table into your report. Use the same split and metric for competitors. Record cold and warm timings separately, including synchronization on accelerators.

| Run | Revision | Data version and split | Model and configuration | Seed | Device and versions | Updates | Wall time | Metric | Error analysis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | | | | | | | | | |
| Change | | | | | | | | | |

## Report and peer review

1. State a falsifiable claim and the decision it informs.
2. Describe inputs, permission, preprocessing, exclusions, split boundaries and a realistic distribution shift.
3. Include one command to reproduce the main result, the environment, a resource budget and the most important test.
4. Show the baseline and change, a plot with units, spread across runs and at least two individual errors.
5. Explain what failed, who might be affected, where the model should not be used and what would change the conclusion.

Award 0 for missing evidence, 1 for partial evidence and 2 for independently reproduced evidence in each of data separation, baseline fairness, correctness, uncertainty and communication. Return a score out of ten with a concrete suggested improvement. Share a public-safe summary in [Show and tell](https://github.com/dmoliveira/pytorch-atlas/discussions/categories/show-and-tell). Remove private records, credentials and proprietary logs before sharing.

## Two projects with reference runs

These studies are suitable for a lab meeting before committing to a semester project. The reports contain measured runs. Change one assumption, repeat the experiment and discuss which claims survive.

### Vision · Can translations buy robustness?

[Inspect twelve images](https://dmoliveira.github.io/pytorch-atlas/#study/digits) · [Program](examples/digit_robustness.py) · [Report](docs/digit-study.json)

Use the bundled optical digit data and the two-stage network in [module 21](docs/notebooks/21.ipynb). The same 450 images are scored unchanged and shifted a single column in each direction. Augmented training draws independent horizontal offsets from −1, 0 and 1. Zero fills the uncovered column. The first twelve images by split order appear in the gallery.

1. Reproduce the six paired runs. For each seed compute the change in clean, left and right accuracy in percentage points. Keep row IDs aligned.
2. Test an untrained disturbance, such as one row upward. Compare with a classifier trained on both axes. Set a maximum tolerable clean error increase before observing results.
3. Keep a new split out of all tuning. Report variation across seeds separately from uncertainty over test examples. If bootstrapping examples, resample paired predictions together.
4. Show a success and a failure. Explain whether translation clipped part of the original ink. Do not generalize the observed difference to other cameras or handwriting collections without new data.

### Sequence modeling · Can a decoder combine familiar concepts?

[Replay all checkpoints](https://dmoliveira.github.io/pytorch-atlas/#study/language) · [Program](examples/character_gpt.py) · [Report](docs/character-study.json)

The 216 sentences cross six sites, six colors and six animals. The validation set contains six color–animal pairs across all six sites. The original data generator fixes the sentence grammar and the sound of each animal. The GPT has two pre-normalized residual blocks, four heads per block, width 48 and 53,310 trainable parameters.

1. Compare the smoothed character bigram and the GPT on the same validation characters. Include the final newline and exclude right padding. Verify the mask by changing a suffix and comparing earlier logits.
2. Contrast teacher-forced negative log likelihood with greedy exact-match accuracy on the completion. A low average loss can hide one early error that changes the entire continuation.
3. Rotate the held-out pairs by shifting the color index. Vary seeds within each fold. Add a lookup rule that extracts the animal and returns its most frequent observed sound. Explain why this simple rule is a strong baseline on a fixed grammar.
4. Add distractor nouns and change where the animal appears. Keep prompt templates independent across splits when testing transfer to unseen phrasing. Report all failures and discuss which correlations the original model could exploit.

```bash
python examples/digit_robustness.py --report runs/digits-01.json
python examples/character_gpt.py --seed 13 --steps 400 --report runs/language-01.json
```

Each report path must be new. Keep the reference reports in `docs/` unchanged until a replacement has been independently reviewed. Use [Discussions](https://github.com/dmoliveira/pytorch-atlas/discussions/categories/show-and-tell) to share your command, hypothesis, metric and one counterexample.
