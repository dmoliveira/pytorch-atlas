# Why might the best model appear halfway through training?

A network fits a handful of noisy measurements from a smooth process. The training curve keeps falling. On a separate reference grid the error first falls and then rises. A model with enough flexibility can begin by learning a broad shape and later follow quirks in individual measurements. A learning curve lets you inspect that change over time.

First check that the curves are comparable. Which examples produced each point? Is the quantity a sum or a mean? Are dropout and data augmentation active? Are the two losses measured before or after the same optimizer update? A discrepancy in any of these choices can look like a generalization gap.

A validation curve can guide checkpoint selection. Using it repeatedly makes the chosen checkpoint dependent on those validation observations. Reserve a separate test set for a final assessment. The uncertainty in judging a model trained on twelve noisy points may be much larger than the difference between two nearby checkpoints.

## Simulate an early stopping decision

Suppose you evaluate every ten updates. Save a checkpoint whenever validation MSE falls strictly below the best previous value. Stop after two consecutive checks without improvement. The patience is counted in evaluation events.

| Update | Training MSE | Validation MSE | Checks since best |
| --- | --- | --- | --- |
| 10 | 0.35 | 0.30 | 0 |
| 20 | 0.20 | 0.15 | 0 |
| 30 | 0.11 | 0.12 | 0 |
| 40 | 0.07 | 0.14 | 1 |
| 50 | 0.04 | 0.13 | 2 |

Update 50 improves on update 40 while remaining worse than the best at update 30. The rule stops at 50 and restores 30. It does not promise that further training could never improve again. Patience controls a tradeoff between compute and the chance of stopping during a temporary fluctuation.

### Quick check

If validation is measured every five updates and patience is three checks, how many additional updates follow the last improvement before stopping, assuming there are no more improvements?

> Count complete intervals between measurement events.

**15** updates. Recording twice as frequently changes the amount of training represented by the same patience setting.

## Explain why validation can fall below training

The lab draws twelve observations from a sine function and adds noise to their targets. Its 101 validation inputs use the exact sine function without noise. A predictor that recovers the clean function perfectly would still disagree with its noisy training labels. Lower validation MSE is therefore entirely plausible. This artificial setup lets you see the underlying function in a way real experiments rarely permit.

Both curves are measured inside `no_grad()` after `opt.step()`. The first stored point corresponds to update 1. Python list indices start at zero, so the printed update adds one to the index of the minimum. The recorded best is 68. The script writes an image but keeps the model at its final parameters. Retaining the best state requires a separate copy or checkpoint file when the metric improves.

## Compare patience with a minimum improvement

An experiment shows tiny changes comparable to measurement noise. Introduce a rule that saves a checkpoint only when the decrease exceeds a specified margin. Follow the rule with two margin choices.

```python
curve = [.30, .20, .198, .197, .16, .17, .18]

def select(values, margin):
    best, at, misses = float("inf"), 0, 0
    for step, value in enumerate(values, 1):
        if value < best - margin:
            best, at, misses = value, step, 0
        else:
            misses += 1
            if misses == 2:
                return at, step
    return at, len(values)

print(select(curve, 0), select(curve, .01))
assert select(curve, 0) == (5, 7)
assert select(curve, .01) == (2, 4)
```

With no margin the small improvements keep training alive through check five. With a margin of 0.01 the procedure stops at check four and misses the later decrease. This counterexample explains why the stopping rule itself is a hyperparameter. Choose its scale in the units of the monitored metric.

## Investigate a misleading plot

A colleague records the training loss on the last mini-batch of each epoch with dropout enabled. The validation curve averages every held-out example with dropout disabled. Training loss is noisy and usually higher. Design a diagnostic plot that would make a generalization comparison easier to interpret.

> Hold both the model state and evaluation procedure fixed. Identify the samples behind each point.

### Worked solution

At each chosen update, switch to evaluation mode and compute the same metric on a fixed representative training subset and on the validation set. Use the same preprocessing without random augmentation, sum per-example losses and divide by the actual counts. Restore training mode afterward. Plot these two curves against the same update axis and show the optimization loss separately. With repeated seeds, display variation across runs and mark the selection rule. A persistent gap is easier to interpret after removing differences in mode and sample selection.
