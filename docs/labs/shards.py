"""Shard files across ranks and workers

A large dataset often arrives as numbered files. First assign files to training ranks, then partition each rank among its loader workers. With equal worker counts, a combined ID can identify each reader uniquely.

Reader r × W + w visits every R × W files, where R is rank count and W is workers per rank. A real reader opens only its assigned files. A single shared shuffled manifest per epoch prevents inconsistent permutations. File sizes may still create stragglers.

Nineteen files are split across three ranks and two workers per rank. What files go to rank 1, worker 0?

Its flat reader ID is 1 × 2 + 0 = 2. The stride is six, giving file numbers 2, 8 and 14. Only reader zero gets a fourth file, number 18. Equal file counts would still leave row counts uncertain.

Try 19 files, three ranks and two workers. Verify complete coverage. Why might equal file counts lead to unequal training times?

One reader gets four files and five get three. If file sizes vary widely, balance by estimated rows or bytes and ensure each rank participates in matching training collectives.

When should the file assignment happen?|Before opening file contents|After every rank reads all bytes|Only after decoding images

Partitioning at the file boundary saves network and decoding work.

PyTorch · Multi-process data loading|https://docs.pytorch.org/docs/stable/utils/data.html#multi-process-data-loading
"""

from itertools import chain

files = [f"part-{n:02}.parquet" for n in range(19)]
ranks, workers = 3, 2
parts = []
for r in range(ranks):
    for w in range(workers):
        reader = r * workers + w
        part = files[reader :: ranks * workers]
        parts.append(part)
        print(reader, part)
assert sorted(chain.from_iterable(parts)) == sorted(files)
