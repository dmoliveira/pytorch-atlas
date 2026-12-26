"""Partition a shuffled dataset

Data-parallel training gives each rank a model replica. A distributed sampler decides which records each replica sees. All ranks must start with the same dataset ordering and shuffle seed, then choose disjoint positions in a shared permutation when evenly divisible.

Call set_epoch before creating the loader iterator each epoch. For uneven sizes the default sampler pads by repeating some examples. Dropping the tail trades duplication for omitted rows. Either choice can bias validation if ignored.

With ten records and three ranks, how many index slots will the default sampler allocate? How many are repeats?

Each rank receives the ceiling of 10 / 3, which is four. Twelve slots cover ten records, so two slots repeat earlier indices. Changing the epoch changes the seeded order and can change which indices repeat.

Simulate three ranks over ten rows. Compare drop_last=True and False and count unique and repeated IDs.

Padding gives four rows per rank and two repeats globally. Dropping gives three rows per rank and one omitted example. Deduplicate evaluation records by stable ID or use an exact evaluation partition.

What should be different across ranks?|Rank ID|Shuffle seed for the same sampler epoch|Dataset order before sampling

Different ranks take different slices of a common order.

PyTorch · DistributedSampler and epoch shuffling|https://docs.pytorch.org/docs/stable/utils/data.html#torch.utils.data.distributed.DistributedSampler
"""

from torch.utils.data import DistributedSampler

data = list(range(10))
for epoch in (0, 1):
    shards = []
    for rank in range(3):
        sampler = DistributedSampler(data, num_replicas=3, rank=rank, seed=5)
        sampler.set_epoch(epoch)
        shards.append(list(sampler))
    print(shards)
    assert len(set().union(*shards)) == 10
