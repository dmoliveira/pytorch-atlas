# How much of a batch is real data?

A student builds a model for compiler diagnostics. One message is two tokens long, another is twelve and the next is empty. A Python list happily stores all three. A dense matrix needs a single width, so stacking the raw vectors fails. The function that takes a list of examples and turns it into one training batch is the collation function.

Padding is one way to build the rectangle. Choose a maximum length, copy each sequence into its row and put a reserved value in unused positions. Also provide a Boolean mask identifying positions that came from the original data. The mask tells a later operation which entries can participate in a sum, a loss or an attention calculation. The numerical padding value alone has no universal meaning.

Choose a convention and pass it through the pipeline explicitly. In this lesson a true entry means a valid token. Some downstream operations accept a mask marking excluded positions, which requires a logical inversion. Check the receiving function by running a two-token example where one position is clearly padding.

## Count useful slots and wasted work

Four messages have lengths 2, 3, 8 and 9. First form a single batch, then try two batches paired by length. For a batch with `B` rows and maximum length `T`, the dense rectangle contains `B × T` positions.

| Group | Lengths | Allocated | Real | Padding |
| --- | --- | --- | --- | --- |
| All messages | 2, 3, 8, 9 | 36 | 22 | 14 |
| Short pair | 2, 3 | 6 | 5 | 1 |
| Long pair | 8, 9 | 18 | 17 | 1 |

The single batch spends `14 / 36`, roughly 39 percent, of its slots on padding. The paired batches use 24 slots, with only two padded. If every query compares with every key in a dense attention layer, the score matrices contain `4 × 9² = 324` entries together versus `2 × 3² + 2 × 9² = 180` entries after grouping. This counts possible scores. Actual runtime also depends on the kernels and overhead of extra calls.

### Quick check

Pair lengths 2 and 9 in one batch and 3 and 8 in the other. How many padding slots are allocated in total?

> Each pair has two rows. Compute the two rectangle sizes and subtract the same 22 real tokens.

**12**. The two rectangles hold 18 and 16 slots. Saving space comes largely from pairing similar lengths.

## Walk from the data loader to the mask

`DataLoader` collects three one-dimensional tensors and passes a list to `collate`. The function calls `pad_sequence` with `batch_first=True`. That puts examples on axis zero and time on axis one. Every generated token starts at 1, so `ids.ne(0)` is a safe test for validity in this dataset.

The returned tuple is unpacked by `next(iter(...))`, which requests just the first batch. Counting true entries gives `1 + 2 + 3 = 6`. Flipping the mask with `~` exposes the other three entries. If a vocabulary later assigns ID zero to a real token, this code silently erases it. Test the contract at the boundary between tokenization and collation.

## Keep a real zero and an empty row

Build the mask from lengths instead of comparing values. Before running the program, decide what average each row should report and how the empty row should be identified downstream.

```python
import torch
from torch.nn.utils.rnn import pad_sequence

rows = [torch.tensor([0., 6.]), torch.tensor([4.]), torch.empty(0)]
lengths = torch.tensor([len(row) for row in rows])
values = pad_sequence(rows, batch_first=True)
valid = torch.arange(values.shape[1])[None, :] < lengths[:, None]
averages = values.masked_fill(~valid, 0).sum(1) / lengths.clamp_min(1)
print(valid.tolist(), averages.tolist())
assert valid.sum().item() == 3 and valid[0, 0]
torch.testing.assert_close(averages, torch.tensor([3., 4., 0.]))
```

The comparison combines a row of position indices with a column of lengths. Position zero is valid for the first two sequences, and only the first sequence includes position one. The clamped denominator avoids division by zero. The third output is a placeholder. Use `lengths > 0` to exclude it from a mean over nonempty messages. Comparing values against zero would have changed the first average from 3 to 6.

## Design a batch under a token budget

A device can hold at most 32 padded token positions. Messages arrive with lengths 4, 7, 8, 9 and 16, in that order. Pack them greedily, closing a batch just before the next addition would exceed the budget. Explain why tracking only the sum of lengths would give the wrong first batch.

> Recompute the maximum length each time you consider a new row. The whole rectangle can grow.

### Worked solution

The first three fit in `3 × 8 = 24` positions. Adding the fourth would require `4 × 9 = 36` despite a raw sum of 28. Close the first batch and put 9 and 16 together in exactly 32 positions. Total padding is `24 + 32 − 44 = 12`. If a single message exceeds capacity, choose an explicit truncation, chunking or rejection policy. Avoid a loop that retries an impossible item forever.
