# Can every worker take the same number of steps without seeing the same data?

Four training processes need different examples from one dataset. If every process independently shuffles the full table and then takes its own first quarter, some records will appear several times and others will disappear. The processes need a shared notion of order and a rule for dividing it.

In distributed training a rank is one process’s identifier inside a group. World size is the number of participating processes. A distributed sampler can create the same shuffled list of indices on every rank, then take a different strided slice for each rank. This needs a consistent dataset size and index ordering across processes. Equal random seeds cannot repair different file manifests.

Synchronous training also needs compatible numbers of collective operations. A final shard with one fewer example may produce one fewer batch. The sampler therefore offers a choice between extending the list with repeated indices and trimming off a tail so each rank receives the same length. Both policies affect which examples contribute to an epoch.

## Partition one published permutation

Seven records have been shuffled into the order `[5, 1, 6, 0, 3, 2, 4]`. Three ranks need equal sample counts. Rounding seven up to the nearest multiple of three gives nine positions. Reuse the first two indices to fill the gap, then take every third entry.

| Rank | Positions in padded order | Assigned IDs | IDs if tail dropped |
| --- | --- | --- | --- |
| 0 | 0, 3, 6 | 5, 0, 4 | 5, 0 |
| 1 | 1, 4, 7 | 1, 3, 5 | 1, 3 |
| 2 | 2, 5, 8 | 6, 2, 1 | 6, 2 |

Padding exposes every record and repeats 5 and 1. Dropping exposes six records and leaves out 4 this epoch. If each sample contributes the same weight to the loss, the repeated records receive twice the influence. Shuffling again for the next epoch changes which positions are repeated or dropped. For evaluation, use a coverage policy that can count each real observation once.

### Quick check

With 23 records and four ranks, how many extra index positions are needed under the padding policy?

> Find the smallest multiple of four that covers 23.

**1**. Twenty-four positions yield six samples on each rank. One of the original records occupies a second slot.

## Reconstruct the first recorded epoch

The lab constructs one `DistributedSampler` per simulated rank with the same seed. Calling `set_epoch(epoch)` before consuming the sampler changes the common shuffle across epochs. Rank varies across the inner loop. Each rank receives four indices, giving twelve slots for ten original records.

Interleave the first entries from the three printed lists to recover the start of the shared order, `[1, 4, 9]`. The last two entries of the reconstructed list repeat 1 and 4. The assertion checks that the union contains ten distinct IDs. For a stricter test, also inspect the number of visits per ID and the length assigned to every rank.

## Separate sampler trimming from batch trimming

PyTorch exposes a second `drop_last` option on the data loader. Observe what happens when each rank has three assigned examples and its local batch size is two. Use sequential ordering to make every missing ID visible.

```python
from torch.utils.data import DataLoader, DistributedSampler

data = list(range(7))
seen = []
for rank in range(3):
    sampler = DistributedSampler(data, 3, rank, shuffle=False, drop_last=False)
    loader = DataLoader(data, sampler=sampler, batch_size=2, drop_last=True)
    batches = [batch.tolist() for batch in loader]
    print(rank, list(sampler), batches)
    seen.extend(batches[0])
assert sorted(seen) == list(range(6))
```

The sampler gives rank zero `[0, 3, 6]`, rank one `[1, 4, 0]` and rank two `[2, 5, 1]`. The data loader independently removes each final one-item batch. The two replicas disappear, and so does the original ID 6. A sampler reporting full coverage does not guarantee that the training loop processes every sample.

## Preserve an unbiased evaluation count

A validation set has ten unique images. The three-rank sampler extends it to twelve slots by repeating two images. The model correctly classifies eight unique images, including both repeated ones. Calculate accuracy with and without deduplication. Propose a way to obtain the unique-image result while preserving equal forward counts.

> Separate the need to execute a padded batch from the decision to count each slot in the metric.

### Worked solution

Counting every slot yields `10 / 12`, about 83.3 percent. Counting each image once gives `8 / 10`, or 80 percent. Carry a validity flag for original versus padded positions in the common order. Run the same number of forward passes on every rank, then sum correct and total counts using only valid positions. If stable IDs and predictions are available, gather and deduplicate by ID as a small-scale reference check.
