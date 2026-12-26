"""Send a reward backward through a grid

A robot moves on a three by three grid. The center is a wall. Entering the lower-right goal pays one and ends the episode. Every other move pays zero. The Bellman optimality update chooses the largest immediate reward plus discounted future value across legal moves.

Start with all values zero. In a synchronous sweep each state reads only from the previous table. A state one move from the goal gets value one immediately. More distant states must wait for the wave of values to reach them. The goal stays at zero because the reward was already paid on entry.

At discount 0.9, what value reaches the upper-left corner after four sweeps?

The shortest route takes four moves, with three discounts before the reward is paid. The value is 0.9³ = 0.729.

Change the discount to 0.5. Derive the new start value. Does the preferred path length change for discounts strictly between zero and one?

A four-move trip pays after three discounts, giving 0.5³ = 0.125. With only a positive terminal reward, shorter paths retain more value at any discount strictly between zero and one.

Why leave the terminal value at zero?|Its entry reward was already counted and no actions follow|An optimal goal is worthless|Every legal move must cost one

A terminal state has no future return. Including another unit of value there would count the goal twice.

David Silver · Reinforcement Learning, Planning by Dynamic Programming|https://www.davidsilver.uk/teaching/
"""

import numpy as np

wall, goal, gamma = 4, 8, 0.9


def neighbors(i):
    row, col = divmod(i, 3)
    for r, c in [(row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)]:
        if 0 <= r < 3 and 0 <= c < 3 and 3 * r + c != wall:
            yield 3 * r + c


value = np.zeros(9)
for step in range(1, 6):
    new = value.copy()
    for i in range(9):
        if i not in (wall, goal):
            new[i] = max(float(j == goal) + gamma * value[j] for j in neighbors(i))
    print(step, "start", round(new[0], 4), "changed", np.count_nonzero(new != value))
    value = new
print(value.reshape(3, 3))
np.testing.assert_allclose(value[0], gamma**3)
