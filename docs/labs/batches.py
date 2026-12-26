"""Collate variable sequences

A map-style dataset answers requests for individual samples. A sampler chooses indices, and a collator turns the selected samples into a batch. Variable-length text breaks simple stacking.

Reserve zero for padding and pad only to the longest sequence in this batch. A Boolean mask distinguishes actual tokens. Counting padded slots lets you estimate wasted work before experimenting with length-based buckets.

Three sequences have lengths 1, 2 and 3. How many cells in the padded batch should the mask mark valid?

The batch occupies 3 × 3 = 9 cells. Six hold real tokens and three hold padding. The second mask row is true, true, false. Zero must be reserved for padding for this comparison to work.

Add a sample of length eight. Count wasted slots when all four samples share one batch and compare two batches sorted by length.

One batch uses 32 slots for 14 tokens. Pairing lengths 1 and 2, then 3 and 8, uses 20 slots. Grouping saves twelve slots here.

What does collate_fn receive with automatic batching?|A list of selected samples|An optimizer|An entire epoch

The collator merges samples after index selection and before the training loop consumes them.

PyTorch · Padding variable-length sequences|https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pad_sequence.html
"""

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader


def collate(rows):
    ids = pad_sequence(rows, batch_first=True, padding_value=0)
    return ids, ids.ne(0)


rows = [torch.arange(1, n + 1) for n in (1, 2, 3)]
ids, mask = next(iter(DataLoader(rows, batch_size=3, collate_fn=collate)))
print(ids, mask, "waste", (~mask).sum())
assert mask.sum() == 6
