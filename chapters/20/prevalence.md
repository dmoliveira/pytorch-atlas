# Why did a useful alarm become a noisy queue?

A factory tests a defect detector on a balanced collection of faulty and good components. The inspection team is pleased with the alerts. On the production line, defective items are rare and most alerts turn out to be false. The detector can behave exactly as it did during testing and still create this experience.

Start with two conditional rates. Sensitivity, also called the true positive rate, measures the share of defective parts flagged. The false positive rate measures the share of good parts flagged. Precision reverses the conditioning. Among the flagged parts, what fraction are actually defective? To answer that question, you need the relative sizes of the two starting groups.

Let `π` be the defect rate, `s` the sensitivity and `f` the false positive rate. In a population of size N, the expected number of true alerts is `Nπs`. The expected number of false alerts is `N(1 − π)f`. Dividing the first by their sum gives the population precision `πs / (πs + (1 − π)f)` whenever alerts have positive probability.

## Account for every part on one shift

A line processes 20,000 parts. Two percent are defective, the detector catches 95 percent of those and it flags one percent of the good parts. Work through the two populations separately.

| True condition | Population | Alert | No alert |
| --- | --- | --- | --- |
| Defective | 400 | 380 | 20 |
| Good | 19600 | 196 | 19404 |
| Total | 20000 | 576 | 19424 |

The inspection team receives 576 alerts, of which 380 correspond to defects. Precision is about 66 percent. The false positive rate is one percent of the 19,600 good parts. The false share of the queue is about 34 percent of the 576 alerts. Confusing these denominators can lead to a serious underestimate of review workload.

Now imagine halving the defect rate with improved manufacturing. The pool of defective parts shrinks while the pool of good parts grows slightly. At unchanged conditional rates, the model produces fewer true alerts with almost as many false ones. Precision declines even as the factory improves.

### Quick check

At the new defect rate of one percent and the same 20,000 parts, how many true alerts are expected if sensitivity stays at 95 percent?

> Find the new number of faulty parts, then apply the sensitivity only to those parts.

**190** true alerts. There are 200 faults and ten expected misses. The good parts generate another 198 alerts under the same one-percent false positive rate.

## Check the constant-rate assumption in the lab

The program fixes the true positive rate at 0.9 and the false positive rate at 0.02. It changes only the fraction of faulty parts. At a one-percent fault rate, 100 of 10,000 parts are faulty. The expected counts are 90 true alerts and 198 false alerts. The ratio is 0.3125, while recall remains 0.9.

At a fault rate of 0.1 percent the calculation gives 199.8 expected false alerts. Fractional values are meaningful expectations across repeated batches. One observed production shift must have integer counts. The assertion verifies the Bayes calculation under fixed conditional rates. If the new environment changes lighting, materials or defect types, estimate the rates again using labeled production data.

## Simulate the variability of small shifts

Even stable probabilities can produce large swings in daily precision. Simulate many shifts with five truly faulty items and 495 good ones. Measure the distribution of the resulting precision and compare pooled counts with the population calculation.

```python
import numpy as np

rng = np.random.default_rng(4)
tp = rng.binomial(5, .9, 10000)
fp = rng.binomial(495, .02, 10000)
total = tp + fp
daily = tp[total > 0] / total[total > 0]
pooled = tp.sum() / total.sum()
expected = 4.5 / (4.5 + 9.9)
print(np.quantile(daily, [.1, .5, .9]), pooled)
assert abs(pooled - expected) < .01
assert np.quantile(daily, .1) < pooled < np.quantile(daily, .9)
```

The pooled ratio settles near 0.3125. Individual days can differ considerably because both alert counts are random. Pooling gives more weight to days with larger queues. Record days with no alerts separately because their daily precision has no denominator.

## Design for a limited review desk

A factory processes 50,000 parts per day. The defect fraction is 0.004 and sensitivity is 0.9. The inspection desk can handle 300 alerts per day. Derive the largest false positive rate consistent with that capacity in expectation. Explain why a deployment may need additional headroom.

> Reserve part of the queue for expected true alerts. Divide the remaining capacity by the number of good parts.

### Worked solution

There are 200 faulty parts and 180 expected true alerts. At most 120 expected false alerts fit. Dividing by 49,800 good parts gives about 0.00241, or 0.241 percent. A policy operating exactly at that expected workload will exceed capacity on some shifts. Estimate queue-size percentiles, account for variable arrival times and check how threshold changes affect sensitivity. The two conditional rates usually move together when a threshold changes.
