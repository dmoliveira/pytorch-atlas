# Did the learning rate help, or did the run start in a better place?

Two training runs finish with validation errors of 0.08 and 0.12. The first used a higher learning rate, a different initialization and a new data order. Any of those differences could explain the result. An experiment becomes informative when you know exactly what changed between the runs you intend to compare.

A hyperparameter sweep trains several configurations under a planned protocol. Decide the metric, training budget, validation split and candidate values before inspecting the winners. A seed controls pseudorandom choices within a particular implementation. Repeating a seed under two rates can give you a matched pair of initial conditions. Repeating several such pairs shows how the comparison varies across starts.

The question also depends on what you hold fixed. Comparing after 30 updates tests progress within that budget. Comparing the best reachable performance after long training asks something else. A faster initial descent might plateau higher, and one configuration may take more time per update. Record both quality and the resource constraint relevant to the use case.

## Read the sweep as paired differences

Imagine measuring validation MSE for two rates using the same initial weights for each seed. Define the difference as fast-rate error minus slow-rate error. Negative values favor the faster rate.

| Seed | Slow rate | Fast rate | Difference |
| --- | --- | --- | --- |
| 0 | 0.30 | 0.20 | −0.10 |
| 1 | 0.12 | 0.15 | 0.03 |
| 2 | 0.48 | 0.31 | −0.17 |

The means are 0.30 and 0.22. The paired differences average −0.08. Looking only at the winning mean would hide the regression for seed 1. Looking only at each method’s single best run would favor the slower rate because 0.12 is the smallest number in the table. Selecting a lucky seed answers a poor question if deployment starts from a fresh random initialization.

### Quick check

A fourth pair has slow-rate error 0.25 and fast-rate error 0.29. What is the updated mean difference, using fast minus slow?

> The first three differences sum to −0.24. Include the new positive difference before dividing.

**-0.05**. The sum is now −0.20 across four pairs. The two rates each win twice, yet the average difference still favors the faster one.

## Follow the seed through the lab

One hundred feature values are generated on a grid. The split holds out every fifth row, leaving 80 for fitting and 20 for validation. Within the nested loops `torch.manual_seed(seed)` runs immediately before model creation for each rate. The pair therefore starts with the same randomly initialized line. A fresh optimizer also prevents state from leaking between configurations.

Five seeds and two rates produce ten fitted models and 300 full-batch updates. The program writes results to `runs/sweep.json` with the seed, rate, validation MSE and PyTorch version. The recorded first pair has errors near 0.938 and 0.020. Inspect the other pairs before choosing a rate. This fixed grid tests interpolation for a noiseless linear relation, so it says little about robustness to new measurement distributions.

## Catch a broken pairing in a results file

A worker returns its measurements in a different order. Combine them using seed IDs, then see how pairing by row position would change the apparent win count. Use deliberately simple data to isolate this bookkeeping issue.

```python
import numpy as np

slow = {0: .30, 1: .12, 2: .48}
fast = {2: .31, 0: .20, 1: .15}
assert slow.keys() == fast.keys()
paired = np.array([fast[k] - slow[k] for k in sorted(slow)])
by_row = np.array(list(fast.values())) - np.array(list(slow.values()))
print(paired, by_row)
np.testing.assert_allclose(paired.mean(), by_row.mean())
assert (paired < 0).sum() == 2 and (by_row < 0).sum() == 1
```

The mean difference remains unchanged because subtraction is linear and all observations are present. The individual comparisons change, which can corrupt win counts, error bars and any investigation of a difficult seed. Use explicit run identifiers and reject duplicate or missing pairs before summarizing.

## Budget a confirmatory experiment

You have enough compute for 24 complete training runs. Four candidate rates and a separate test set are available. Design a protocol that uses multiple seeds for selection, leaves room to estimate variability for the chosen configuration and avoids choosing on test performance.

> Decide beforehand how many runs belong to selection and how many belong to the final report.

### Worked solution

One plan uses four shared seeds across four rates for 16 validation runs. Select the rate by a predeclared mean validation metric with a deterministic tie rule. Lock the pipeline and run eight new seeds at that rate for the final report. Evaluate the fixed set of eight models once on the test set and report the distribution across seeds. This measures initialization variability conditional on the dataset split. Assessing sampling variation across populations would require additional data or an appropriate resampling design.
