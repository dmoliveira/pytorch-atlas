"""Teach a student with soft targets

A teacher chooses a class and also expresses how plausible the alternatives are. Divide its logits by a temperature above one to expose more of that structure. Give a student the same temperature and penalize the KL divergence from the teacher distribution to the student distribution.

Fit a tiny linear student to a frozen table of teacher logits. Multiply the soft loss by temperature squared to compensate for the approximate shrinkage of logit gradients at high temperature. Also train on hard labels at ordinary temperature. Measure agreement on these examples only. This isolates the objective from the challenge of compressing a large model.

For teacher scores [7, 3, 0], which of the two losing classes should receive more probability after smoothing?

The middle score, 3, still wins over 0. A positive temperature preserves ranks and changes the relative probability gaps.

Add the same constant to each of the teacher’s scores within one row. Will the soft targets change? Why?

The common exponential factor cancels between numerator and denominator. A shift changes neither the distribution nor the teacher’s preferred class. Relative gaps carry the information.

Which argument of PyTorch’s kl_div receives the student log probabilities here?|The first argument|The second argument|The reduction argument

With a probability target, kl_div takes log predictions first and target probabilities second. Batchmean averages the summed per-class divergences over examples.

Hinton, Vinyals & Dean · Distilling the Knowledge in a Neural Network (2015)|https://arxiv.org/abs/1503.02531
"""

import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(5)
torch.set_num_threads(1)
x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
teacher = torch.tensor(
    [[7.0, 3.0, 0.0], [0.0, 6.0, 2.0], [0.0, 2.0, 6.0], [4.0, 0.0, 2.0]]
)
temperature = 3.0
target = (teacher / temperature).softmax(-1)
student = nn.Linear(2, 3)
opt = torch.optim.Adam(student.parameters(), lr=0.05)
for step in range(151):
    logits = student(x)
    soft = (
        F.kl_div((logits / temperature).log_softmax(-1), target, reduction="batchmean")
        * temperature**2
    )
    hard = F.cross_entropy(logits, teacher.argmax(1))
    loss = 0.7 * soft + 0.3 * hard
    if step in (0, 50, 150):
        hits = (logits.argmax(1) == teacher.argmax(1)).sum().item()
        print(
            f"{step}   scaled KL {soft.item():.3f}   hard CE {hard.item():.3f}   agreement {hits}/4"
        )
    if step == 0:
        start = loss.item()
    opt.zero_grad()
    loss.backward()
    opt.step()
assert loss.item() < start
