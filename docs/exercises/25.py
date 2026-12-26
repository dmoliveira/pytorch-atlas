"""Exercise 25 · Stop the return at a terminal transition

Write targets(rewards, ended, next_q, gamma) for one-step Q-learning. rewards is a vector of floating rewards, ended is a boolean vector and next_q has one row of possible next-action values per transition. Return detached training targets of shape [batch]. An ended episode has no future reward. A time-limit truncation with a valid successor is encoded as False for this exercise. An ended row may contain NaN in next_q.

Hint — Choose the best action independently per successor. Select a safe value for terminal rows before adding the discounted estimate. Run the entire calculation with gradient tracking off.
"""

import torch


class PendingExercise(Exception):
    pass


def targets(rewards, ended, next_q, gamma):
    raise PendingExercise  # Replace this line with your implementation.


def check(fn):
    r = torch.tensor([1.0, -2.0, 3.0], requires_grad=True)
    q = torch.tensor(
        [[-4.0, -2.0], [torch.nan, torch.nan], [5.0, 1.0]], requires_grad=True
    )
    stop = torch.tensor([False, True, False])
    y = fn(r, stop, q, 0.5)
    torch.testing.assert_close(
        y,
        torch.tensor([0.0, -2.0, 5.5]),
        msg="Keep a negative maximum for valid actions. Ignore a terminal successor.",
    )
    assert not y.requires_grad, "Compute a fixed target."
    torch.testing.assert_close(fn(r, stop, q, 0.0), r.detach())
    torch.testing.assert_close(
        fn(r[:1], torch.tensor([True]), q[:1], 1.0), r[:1].detach()
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check(targets)
    except PendingExercise:
        print("Pending. Implement targets and run again.")
    else:
        print("Checks passed for targets. Add one test of your own.")
