"""Read a signal in frequency

A vibration sensor records 256 samples per second. Two oscillations can overlap in time yet appear as separate peaks in a frequency representation. A real-valued Fourier transform retains only nonnegative frequencies.

With a one-second window the bins are one hertz apart. For signals that fail to complete whole cycles, the window boundary produces leakage. A Hann taper reduces sidelobes at the cost of a wider main peak.

At 256 samples per second for one second, what is the spacing between DFT bins? Which two bins should contain the tones?

The spacing is sample rate divided by sample count, or 256 / 256 = 1 Hz. Bins 20 and 60 match the tones. The second sinusoid has half the amplitude of the first. A Hann window spreads each peak into neighboring bins.

Change 20 Hz to 20.4 Hz. Compare the five strongest bins with and without a Hann window.

The fractional tone spreads across bins. Compare sidelobes relative to the strongest bin, since tapering also changes overall gain. Longer observations reduce bin spacing.

What is the highest representable frequency at this sample rate?|128 Hz|256 Hz|512 Hz

The Nyquist frequency is half the sampling rate. Frequencies above it alias without appropriate filtering.

SciPy · Fourier transforms|https://docs.scipy.org/doc/scipy/tutorial/fft.html
"""

import numpy as np
import torch
from scipy.fft import rfft, rfftfreq
from scipy.signal.windows import hann

t = np.arange(256) / 256
x = np.sin(2 * np.pi * 20 * t) + 0.5 * np.sin(2 * np.pi * 60 * t)
f = rfftfreq(len(t), d=1 / 256)
for window in (np.ones(256), hann(256, sym=False)):
    amp = abs(rfft(x * window))
    print(f[amp.argsort()[-5:][::-1]])
    np.testing.assert_allclose(
        amp, torch.fft.rfft(torch.from_numpy(x * window)).abs().numpy(), atol=1e-10
    )
