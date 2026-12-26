"""Replace the Q-table with a tiny network

Use the same five-square corridor and replace the table with a network that predicts two action values from a one-hot state. This time a complete replay buffer contains all eight nonterminal state-action transitions. Sample from it repeatedly and update only the selected action at each sampled state.

Freeze a target copy between periodic synchronizations to slow the movement of the bootstrap target. This small DQN-style experiment isolates replay and target updates. It omits image processing, online exploration and the large environment used in Atari research. A deterministic corridor gives us a reference answer.

If a sample enters square four, can arbitrary network predictions for square four change its target?

No. The terminal mask chooses the known reward and discards the bootstrap term. An estimate for a state after termination has no role here.

Set the copy interval longer than the entire training run. What information can propagate back from the goal?

The immediate reward still trains the final right action. Earlier targets always refer to the same untrained copy, so they cannot bootstrap from the learned final value. Parameter sharing may still change earlier predictions.

Which prediction receives a direct loss term for a sampled transition?|The online network’s value for the sampled action|Every action in the target network|Only the maximum online action

Gather indexes the action actually stored in replay. The detached target uses the best estimated next action for bootstrapping.

Mnih et al. · Playing Atari with Deep Reinforcement Learning (2013)|https://arxiv.org/abs/1312.5602
"""

import copy

import torch
from torch import nn

torch.manual_seed(5)
torch.set_num_threads(1)
x = torch.eye(5)
s = torch.arange(4).repeat_interleave(2)
a = torch.tensor([0, 1] * 4)
nxt = (s + 2 * a - 1).clamp_min(0)
done = nxt == 4
online = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 2))
frozen = copy.deepcopy(online).requires_grad_(False)
opt = torch.optim.Adam(online.parameters(), lr=0.01)
for step in range(600):
    i = torch.randint(8, (24,))
    estimate = online(x[s[i]]).gather(1, a[i, None]).squeeze(1)
    future = frozen(x[nxt[i]]).max(1).values
    target = torch.where(done[i], 1.0, 0.9 * future)
    loss = nn.functional.smooth_l1_loss(estimate, target)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if (step + 1) % 30 == 0:
        frozen.load_state_dict(online.state_dict())
pred = online(x[:4]).detach()
print("greedy actions", pred.argmax(1).tolist())
print("right values", [round(v, 3) for v in pred[:, 1].tolist()])
assert (pred.argmax(1) == 1).all() and not target.requires_grad
