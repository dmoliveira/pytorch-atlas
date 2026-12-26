# Why do the depot locations keep moving?

A delivery cooperative wants two depots along a road. Every address will use its closest depot. Once assignments are known, the cooperative can improve each depot location using the addresses it serves. Moving the depots can change those assignments. Lloyd’s algorithm alternates these two decisions until the configuration stabilizes.

For k-means, the objective is the sum of squared Euclidean distances between each observation and its assigned center. Holding centers fixed makes the assignment step independent for every point. Choosing the nearest center minimizes its contribution. Holding assignments fixed separates the problem by center. The arithmetic mean of each nonempty group minimizes that group’s sum of squares.

Each half-step therefore leaves the objective unchanged or lowers it. A monotonic objective gives a useful implementation check. It does not guarantee the globally best grouping. Early choices determine which points become neighbors, and different starting centers can settle in different locally stable configurations.

## Perform both halves of an iteration

Five addresses sit at positions 0, 2, 3, 9 and 11. Start depots at 0 and 3. The nearest-depot boundary lies halfway between them at 1.5. Only address zero belongs to the first depot.

| Phase | First depot group | Second depot group | Squared cost |
| --- | --- | --- | --- |
| Assign at 0 and 3 | 0 | 2, 3, 9, 11 | 101 |
| Move to 0 and 6.25 | 0 | 2, 3, 9, 11 | 58.75 |
| Reassign | 0, 2, 3 | 9, 11 | 43.125 |
| Move to 5/3 and 10 | 0, 2, 3 | 9, 11 | 6.667 |

For the first move, average the second group to get `25 / 4 = 6.25`. Its new boundary with depot zero is 3.125, so both 2 and 3 switch groups. The final means are about 1.667 and 10. The new midpoint lies between 3 and 9, keeping the assignments unchanged. The last cost combines `14/3` from the first group with two from the second.

### Quick check

A single depot serves addresses 2, 3 and 10 under squared distance. Where should it be placed?

> Set the derivative of the sum of squared distances to zero, or average the assigned coordinates.

**5**. The total distance objective matters. The median of three would instead minimize the sum of absolute distances for these addresses.

## Explain the two costs printed per step

The example uses seven positions and starts the depots unusually close together. `addresses[:, None]` forms a column that broadcasts against the row of centers. Each row of `distances` now holds every candidate squared cost for one address. `argmin(1)` picks a center and `min(1).sum()` records the best cost at the current locations.

The new locations use means of the assigned points. If a center is empty, the code leaves it in place. The next cost uses `new[label]` with the old assignments, isolating the benefit of moving the centers. The recorded sequence begins with 346 dropping to 130, then 74 dropping to 40.75. The assertion checks both the reassignment and movement inequalities. Inspect them separately when debugging.

## Exhibit two stable answers for the same addresses

Use three points with two candidate initializations. Run the same update rule until the centers stop moving. Verify the final assignments and compare total costs.

```python
import numpy as np

points = np.array([0., 4., 10.])
for start in ([0., 4.], [4., 10.]):
    centers = np.array(start)
    for _ in range(10):
        labels = ((points[:, None] - centers)**2).argmin(1)
        new = np.array([points[labels == i].mean() for i in range(2)])
        if np.allclose(centers, new):
            break
        centers = new
    cost = ((points - centers[labels])**2).sum()
    print(centers, cost)
    assert cost == (18 if start[0] == 0 else 8)
```

The first run settles at 0 and 7, costing 18. The second settles at 2 and 10, costing eight. Neither assignment changes under another iteration. Several restarts can help discover a better solution. Report the initialization procedure and the distribution of achieved costs.

## Adapt the method to weighted addresses

Two addresses at 0 and 10 generate one and nine daily deliveries respectively. Derive the best single depot location for weighted squared distance. Would these delivery counts change which of two fixed depots is nearest for an individual address?

> Differentiate `1 × c² + 9 × (10 − c)²`. For assignment, compare both costs after multiplying by the same positive weight.

### Worked solution

The derivative is `2c + 18(c − 10)`. Setting it to zero gives `20c = 180`, so the depot belongs at 9. For multiple centers an address’s positive weight multiplies every candidate distance by the same factor. Its nearest fixed depot remains unchanged. Replace the mean update with a weighted mean and evaluate the weighted objective at both half-steps. Capacity constraints would couple assignments and require a different optimization step.
