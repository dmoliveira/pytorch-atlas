# Why could throwing information away improve a signal?

Eight microphones record two sources in a quiet room. In a simplified model each microphone receives a different weighted sum of the same two source amplitudes at each time. The clean observation has eight coordinates but can move in at most two independent directions. Independent microphone noise adds variation outside that plane.

An encoder maps the eight readings to a short code. A decoder maps the code back to eight estimated clean readings. The intermediate code is called a bottleneck. For linear maps with a two-dimensional code, the product of the encoder and decoder weight matrices has rank at most two. Bias terms can translate the reconstruction plane. They cannot create a third independent direction.

Compression helps only when the discarded variation is less useful than the retained variation. If an unusually quiet source matters, a small bottleneck might remove it. The choice of training target matters too. A denoising model trained with clean targets has direct evidence about what should be recovered. A model trained to reproduce noisy inputs receives a different objective.

## Project two channels onto a shared signal

Start with two sensors measuring the same true level `s`. Clean pairs have the form `[s, s]` and lie on a diagonal line. Compress a noisy pair to its mean `m = (x₁ + x₂) / 2`. Reconstruct `[m, m]`. This is the nearest point on that line under squared distance.

| Truth | Noisy pair | Code | Raw MSE | Reconstructed MSE |
| --- | --- | --- | --- | --- |
| 5 | 7, 3 | 5 | 4 | 0 |
| 5 | 7, 5 | 6 | 2 | 1 |
| 5 | 7, 7 | 7 | 4 | 4 |

Opposite errors cancel in the first row. Shared drift survives untouched in the last row because it lies on the same diagonal as the clean signal. For independent zero-mean noise of equal variance `σ²`, the variance of the average is `(σ² + σ²) / 4 = σ² / 2`. Positive correlation adds a covariance term and reduces this gain.

### Quick check

Four independent sensors have zero-mean noise with variance 16 each. What is the noise variance of their average?

> Independent variances add. Dividing an amplitude by four divides its variance by sixteen.

**4**. The sum has variance 64. Scaling by one quarter multiplies the variance by one sixteenth.

## Identify the hidden rank assumption in the program

The first random matrix has 320 rows and two columns. Multiplication by a fixed two-by-eight mixing matrix produces eight-channel samples. All clean samples are linear combinations of its two rows. Independent noise with standard deviation 0.3 adds an expected squared error of about 0.09 per coordinate before denoising.

The network has two linear layers with no intervening activation. Their composition is an affine map with the rank constraint above. The training target is `clean[:256]`. The remaining 64 examples share the same mixing matrix but different source values and noise. The recorded validation MSE drops from roughly 0.101 to 0.031. Check whether the improvement survives a new mixing matrix before assuming the encoder can move to another room.

## Construct noise that no diagonal projection removes

Give two identical clean channels the same noise in one trial and opposite noise in another. Both trials should begin with equal MSE. Predict the errors after reconstruction.

```python
import torch

level = torch.tensor([2., 5., -1.])
clean = level[:, None].repeat(1, 2)
error = torch.tensor([1., -2., 2.])
common = torch.stack([error, error], 1)
opposed = torch.stack([error, -error], 1)
losses = []
for noise in (common, opposed):
    raw = clean + noise
    restored = raw.mean(1, keepdim=True).expand_as(raw)
    losses.append((restored - clean).square().mean().item())
print(losses)
assert losses == [3., 0.]
torch.testing.assert_close(common.square().mean(), opposed.square().mean())
```

Both raw noise patterns contribute the same squared magnitudes. Their directions decide what the bottleneck removes. A single aggregate noise level cannot describe this distinction. Inspect cross-channel residual correlations when the system performs well on simulated independent noise and poorly on real devices.

## Audit a changing installation

A denoiser scores well when random rows from every recording are held out. After microphones are moved it fails. Propose two evaluation splits and one diagnostic that distinguish memorizing the mixing geometry from removing generic noise.

> Decide which samples share a room configuration and what information a deployment to a new room would lack.

### Worked solution

First hold out complete recording intervals within each fixed layout. This checks new source amplitudes and noise without leaking near-duplicate adjacent rows. Then hold out entire microphone layouts, including their clean targets, until evaluation. Compare the noisy baseline and reconstruction errors per layout. With clean evaluation pairs, measure reconstruction error when the input is already clean. Large errors on clean examples from new layouts suggest that the learned plane excludes legitimate signals. More diverse training geometries or explicit recalibration may be needed.
