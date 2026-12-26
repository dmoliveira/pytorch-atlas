"""Track the two halves of k-means

A delivery service needs two depots on a straight road. Minimize the sum of squared distances to assigned depots. With fixed depots each address should choose the nearer one. With fixed assignments each depot should move to the mean of its assigned addresses.

Measure the objective after each half step. Neither move can increase it, but the result can depend on the initial centers. This implementation keeps an empty cluster at its previous location. In higher dimensions the same update works one coordinate at a time.

All addresses assigned to one depot lie at 0, 1 and 8. Which location minimizes squared distance? Would absolute distance give the same answer?

Squared distance picks the mean, (0 + 1 + 8) / 3 = 3. Absolute distance picks the median, 1. The distant point pulls the mean farther right.

Initialize both centers at zero. Inspect the first labels and explain how an empty cluster can recover on the next step.

Equal distances go to the first center. It moves to the global mean while the second stays at zero. The leftmost addresses now prefer the previously empty second center. In other datasets a center may stay empty.

What value minimizes the sum of squared one-dimensional distances?|The arithmetic mean|The median in every dataset|The leftmost point

Setting the derivative to zero makes the signed offsets sum to zero. Absolute distance uses a median instead.

Lloyd · Least Squares Quantization in PCM (1982)|https://evasion.inrialpes.fr/Membres/Franck.Hetroy/Teaching/ProjetsImage/2007/Bib/lloyd-1982.pdf
"""

import numpy as np

addresses = np.array([0.0, 1.0, 2.0, 7.0, 8.0, 9.0, 15.0])
centers = np.array([0.0, 1.0])
previous = np.inf
for step in range(10):
    distances = (addresses[:, None] - centers) ** 2
    label = distances.argmin(1)
    assigned = distances.min(1).sum()
    new = np.array(
        [
            addresses[label == i].mean() if (label == i).any() else c
            for i, c in enumerate(centers)
        ]
    )
    moved = ((addresses - new[label]) ** 2).sum()
    print(step, "assign", round(assigned, 2), "move", round(moved, 2), "depots", new)
    assert moved <= assigned + 1e-9 and assigned <= previous + 1e-9
    if np.allclose(new, centers):
        break
    previous, centers = moved, new
