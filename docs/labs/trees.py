"""Compare trees with a neural net

Trees partition a feature axis at a threshold. Gradient boosting sequentially adds trees to improve the current prediction. A dense neural net updates many weights together. A fair comparison shares observations, splits and a scoring rule.

Generate a nonlinear target with a jump at zero. Standardize inputs using training statistics only. Compare an XGBoost gbtree model and a small PyTorch network on validation MAE. One split and one seed illustrate a protocol, not a universal ranking.

Hold the last three inputs fixed. How much does the target change when the first coordinate goes from −0.001 to +0.001?

Crossing zero activates a term of size 3. The squared second coordinate stays fixed. A tree can put a split close to zero, while this ReLU network must approximate the jump with a continuous function. The outcome still depends on the training procedure.

Repeat with five seeds and an equal tuning budget. Record both training time and MAE. What does a paired comparison buy you?

Subtract model scores within each seed before computing the mean and spread. A difficult split then affects both models, reducing one source of unrelated variation.

What must remain identical across the two validation scores?|Row IDs and metric|Number of layers|Optimizer

A comparison loses meaning if one system sees an easier set of examples.

XGBoost · Training with the scikit-learn API|https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html
"""

import torch
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from xgboost import XGBRegressor

torch.manual_seed(8)
x = torch.randn(600, 4)
y = (x[:, 0] > 0).float() * 3 + x[:, 1].square()
a, b, c, d = train_test_split(x.numpy(), y.numpy(), random_state=8)
scale = StandardScaler().fit(a)
a, b = scale.transform(a), scale.transform(b)
tree = XGBRegressor(
    booster="gbtree", max_depth=3, n_estimators=60, n_jobs=1, random_state=8
)
print("tree", mean_absolute_error(d, tree.fit(a, c).predict(b)))
net = nn.Sequential(nn.Linear(4, 24), nn.ReLU(), nn.Linear(24, 1))
opt = torch.optim.Adam(net.parameters(), lr=0.03)
for _ in range(120):
    loss = (net(torch.from_numpy(a)).flatten() - torch.from_numpy(c)).square().mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
with torch.inference_mode():
    print("net", mean_absolute_error(d, net(torch.from_numpy(b)).flatten().numpy()))
