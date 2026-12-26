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

