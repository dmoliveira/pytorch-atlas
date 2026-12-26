"""Learn a line one mistake at a time

A perceptron predicts a sign from a weighted sum. Append a constant one to each feature vector to learn a bias. If the signed margin y times the score is nonpositive, move the weights toward y times that input. A correctly separated point costs no update.

Try two Boolean functions on exactly the same inputs in exactly the same order. AND has a linear separator. XOR has no such separator in these features. A finite epoch limit makes the second run safe. In general, hitting a limit alone does not prove a dataset is inseparable.

The weights start at zero. On the first negative example [0, 0, 1], what is the first update?

Add the negative example multiplied by its label. The first update is [0, 0, −1], changing only the intercept.

Insert a feature equal to the product of the two original switches. Find weights that separate XOR by hand.

Using features [a, b, ab, 1], weights [1, 1, −2, −0.5] yield −0.5 on both equal pairs and 0.5 on both unequal pairs. The rule is linear in the expanded coordinates.

Which stopping condition certifies strict separation on all training points?|An entire pass without updates|One correctly classified point|A positive bias

A pass without updates leaves the weights unchanged and tests every point against that same separator.

Rosenblatt · The Perceptron (1958)|https://web.stanford.edu/class/psych209a/ReadingsByDate/01_30/Rosenblatt58Perceptron.pdf
"""

import numpy as np

x = np.array([[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 1]])
for name, y in [("AND", [-1, -1, -1, 1]), ("XOR", [-1, 1, 1, -1])]:
    w = np.zeros(x.shape[1])
    mistakes = []
    for _ in range(20):
        updates = 0
        for row, label in zip(x, y):
            if label * (row @ w) <= 0:
                w += label * row
                updates += 1
        mistakes.append(updates)
        if not updates:
            break
    print(name, "updates", mistakes)
    print("signed margins", (y * (x @ w)).tolist())
    assert (mistakes[-1] == 0) == (name == "AND")
