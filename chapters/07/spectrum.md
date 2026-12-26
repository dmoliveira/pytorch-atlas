# How many cycles fit inside a measurement?

A vibration trace looks complicated in time, yet a rotating machine may produce only a few strong repeating patterns. A frequency spectrum asks how strongly the observed samples align with sinusoids at different rates. Each comparison has two components, one against a cosine and one against a sine, so a shift in the starting phase need not erase the evidence for a tone.

The discrete Fourier transform, DFT, computes these comparisons on a grid. For `N` equally spaced measurements at `fₛ` samples per second, the record represents `N / fₛ` seconds. Frequency bin `k` describes a sinusoid completing `k` cycles in that period. Its frequency is `k fₛ / N` hertz. The fast Fourier transform is an efficient way to compute these same coefficients.

For real measurements the negative-frequency coefficients mirror the positive ones through complex conjugation. `rfft` returns the nonnegative side, including the zero-frequency term that measures the total level. When the sample count is even, the final bin represents half the sampling rate, called the Nyquist frequency.

## Decode a small frequency grid

Record 16 samples at eight samples per second. The sample times run from zero to 1.875 seconds. The next regularly spaced sample would begin a new two-second block. The bin spacing is therefore 0.5 Hz.

| Bin | Cycles in block | Frequency | Interpretation |
| --- | --- | --- | --- |
| 0 | 0 | 0 Hz | Constant term |
| 1 | 1 | 0.5 Hz | One slow cycle |
| 3 | 3 | 1.5 Hz | Three cycles |
| 8 | 8 | 4 Hz | Alternating samples |

A 1.5 Hz sinusoid completes exactly three cycles and aligns with bin 3. A 1.7 Hz sinusoid completes 3.4 cycles. Fitting that finite record with periodic grid functions spreads energy across several bins. This is spectral leakage. A taper such as a Hann window reduces the influence of the endpoints. Its tradeoff is a wider main peak and a change in amplitude scaling.

### Quick check

Keep the sampling rate at 8 Hz and record 64 samples. What is the new bin spacing in hertz?

> Divide the sampling rate by the number of samples. Equivalently, invert the duration of the record.

**0.125** Hz. The block spans eight seconds. Frequencies separated by one eighth of a cycle per second differ by one full cycle over that record.

## Explain the extra entries in the printed ranking

The lab creates one second of observations at 256 Hz. A 20 Hz component and a 60 Hz component both land on grid points. The second has half the amplitude of the first. `rfftfreq` uses the interval `1 / 256` in seconds, converting array indices into physically meaningful frequencies.

The code always prints five bin locations. Under the rectangular window, most bins outside the two tones contain only numerical noise. Sorting those tiny values still produces a third, fourth and fifth place. Inspect their magnitudes before declaring extra vibrations. The periodic Hann window spreads each exact tone into adjacent bins. The final assertion compares the complete magnitude vectors from SciPy and PyTorch, avoiding a fragile check on the ranking of near ties.

## Create two frequencies that look identical

Keep the sample rate fixed and compare two cosine waves, one below and one above half the rate. Predict which frequency a spectrum of the faster wave will report.

```python
import numpy as np

rate = 16
time = np.arange(32) / rate
slow = np.cos(2 * np.pi * 3 * time)
fast = np.cos(2 * np.pi * 13 * time)
bins = np.fft.rfftfreq(len(time), d=1 / rate)
peak = bins[np.abs(np.fft.rfft(fast)).argmax()]
print(peak, np.max(np.abs(slow - fast)))
np.testing.assert_allclose(slow, fast, atol=1e-12)
assert peak == 3
```

The 13 Hz wave produces a peak at 3 Hz. At sample index `n` its angle equals `2πn − 2π × 3n / 16`. Cosine repeats every full turn and is symmetric about zero. The samples therefore coincide. This ambiguity is aliasing. A longer recording at the same rate cannot separate these two signals. A suitable acquisition filter and sampling rate must address it before the measurements are collected.

## Evaluate a proposed resolution upgrade

A colleague collects 100 samples at 100 Hz and pads the trace with 900 zeros before taking an FFT. They report a 0.1 Hz bin spacing and claim they can now reliably resolve two unknown nearby tones separated by 0.1 Hz. Evaluate both parts of the claim.

> Count how many seconds of new observations the added zeros provide. Compare a longer physical record with a denser display grid.

### Worked solution

The 1,000-point transform does evaluate frequencies spaced by 0.1 Hz. The original one-second observation still determines the width of its window response. Zero padding samples that response more finely and can help locate the peak of an isolated tone. It supplies no new measurements of the two waves beating against each other. Collect a longer trace under stable conditions and test separation using realistic noise, relative amplitudes and window choice.
