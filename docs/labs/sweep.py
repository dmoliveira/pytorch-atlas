"""Run a reproducible sweep

A single lucky initialization can look like an architectural improvement. Compare learning rates across matched seeds. Keep the split and number of updates fixed. Within a seed, recreate the same starting weights for every candidate.

Write one structured record per run with the metric, configuration and library version. A seed controls particular random streams within an environment. It does not promise identical outcomes across devices or releases. Add a data fingerprint and a source revision in a real project.

How many fitted models and optimizer updates are needed for the whole sweep? What is shared within a seed pair?

Five seeds times two learning rates gives ten fits. Thirty updates per fit gives 300 updates. Resetting the seed before building each model matches its initial parameters within a pair. All fits share the fixed 80-row training and 20-row validation split.

Add a third learning rate of 0.5. Summarize validation MSE by rate using both mean and spread. Which split is still needed?

Use pandas groupby on lr and aggregate mean and std. After selecting a rate, assess it on a fresh test set that never informed the choice.

Why reset the seed inside the rate loop?|Match initial weights across rates|Change the validation labels|Make every rate converge

A paired design reduces variation due to different starting parameters.

PyTorch · Reproducibility and randomness|https://docs.pytorch.org/docs/stable/notes/randomness.html
"""

import json
from pathlib import Path

import torch

out = Path("runs")
out.mkdir(exist_ok=True)
x = torch.linspace(-1, 1, 100)[:, None]
train = torch.arange(100) % 5 != 0
y = 2 * x + 1
rows = []
for seed in range(5):
    for lr in (0.01, 0.1):
        torch.manual_seed(seed)
        m = torch.nn.Linear(1, 1)
        opt = torch.optim.SGD(m.parameters(), lr=lr)
        for step in range(30):
            opt.zero_grad()
            (m(x[train]) - y[train]).square().mean().backward()
            opt.step()
        mse = (m(x[~train]) - y[~train]).square().mean().item()
        rows.append(dict(seed=seed, lr=lr, mse=mse, torch=torch.__version__))
(out / "sweep.json").write_text(json.dumps(rows, indent=2))
print(rows)
