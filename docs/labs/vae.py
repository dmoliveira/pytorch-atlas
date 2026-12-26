"""Generate four-bit patterns with a VAE

Create a tiny dataset of four-bit patterns. Exactly one of the two adjacent pairs is on. Train an encoder to predict the parameters of a one-dimensional Gaussian. A decoder maps sampled latent values to four Bernoulli logits. Sum the bitwise reconstruction loss within each row and average over examples.

A KL term encourages each approximate posterior to stay close to a standard normal prior. Draw fresh latent values from that prior and sample the four bits independently given each value. Report the fraction of valid patterns and inspect the balance between them. Good reconstructions alone do not imply good prior samples.

If four independent fair bits were generated without using the data, what fraction of the 16 possible strings would be valid?

Only 1100 and 0011 are valid. With four independent fair bits the probability is 2/16 = 12.5%.

Try KL weights 0 and 5. Record reconstruction loss, KL, validity and frequency of each valid pattern under matched random draws.

A zero penalty allows codes far from typical prior samples. A strong penalty can make the decoder ignore the code. Compare both metrics and sample counts because validity alone can miss collapse to one pattern.

What distribution produces new latent values when generating without an input?|The standard normal prior|The posterior of an unknown input|The training label histogram

At generation time there is no input to encode. The learned decoder consumes a draw from the prior.

Kingma & Welling · Auto-Encoding Variational Bayes (2013)|https://arxiv.org/abs/1312.6114
"""

import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(7)
torch.set_num_threads(1)
patterns = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
x = patterns.repeat(32, 1)
encoder = nn.Linear(4, 2)
decoder = nn.Sequential(nn.Linear(1, 12), nn.Tanh(), nn.Linear(12, 4))
opt = torch.optim.Adam([*encoder.parameters(), *decoder.parameters()], lr=0.02)
for step in range(401):
    mu, logvar = encoder(x).chunk(2, 1)
    z = mu + (logvar / 2).exp() * torch.randn_like(mu)
    reconstruction = F.binary_cross_entropy_with_logits(
        decoder(z), x, reduction="sum"
    ) / len(x)
    kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).mean()
    loss = reconstruction + kl
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step in (0, 200, 400):
        print(step, f"reconstruction {reconstruction.item():.3f}   KL {kl.item():.3f}")
with torch.no_grad():
    sample = torch.bernoulli(decoder(torch.randn(1000, 1)).sigmoid())
    count = (sample[:, None, :] == patterns).all(-1).sum(0)
    print("pattern counts", count.tolist(), "valid", count.sum().item(), "/ 1000")
    assert torch.isfinite(loss) and 0 <= count.sum() <= 1000
