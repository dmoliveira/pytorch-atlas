# How does a sentence become a matrix?

Compare “robots guide students” with “students guide robots.” The two sentences contain the same words and imply different relationships. A bag of word counts loses that distinction. Before a transformer can use word order, its input representation and processing must make position available somehow.

A tokenizer first turns text into a sequence of discrete symbols. The symbols might be words, subwords or individual bytes. A vocabulary maps them to integer IDs. An embedding layer then retrieves one learned row per ID. If the vocabulary contains `V` entries and each row has width `D`, the table contains `VD` scalars. Integer closeness has no built-in relationship to word meaning. The learned rows and their use in the model carry that information.

A learned absolute position table supplies another vector of width `D` for each index. Adding the word and position rows gives each occurrence a representation with the same width as the original word vector. Other architectures encode position while computing attention. Here the addition is explicit so you can inspect it before any contextual mixing occurs.

## Add two tiny tables by hand

Let the token vectors for “go” and “now” be `[2, 1]` and `[−1, 3]`. A four-slot batch holds “go now go” followed by padding. Give each slot its own two-coordinate position vector. Treat the padding token’s word vector as zero.

| Slot | Token | Word row | Position row | Sum before mask |
| --- | --- | --- | --- | --- |
| 0 | go | 2, 1 | 0, 0 | 2, 1 |
| 1 | now | −1, 3 | 1, 0 | 0, 3 |
| 2 | go | 2, 1 | 0, 2 | 2, 3 |
| 3 | pad | 0, 0 | 1, 2 | 1, 2 |

The repeated word starts with exactly the same row twice. Subtracting the first combined vector from the third gives `[0, 2]`, entirely explained by the position difference. The final slot has become nonzero even though its word vector was zero. If you intend padded rows to be zero at this stage, apply the mask after adding positions.

### Quick check

Move “now” to slot 2 without changing the tables. What is the second coordinate of its combined vector?

> Select the word row for “now” and the position row for slot 2. Add the second entries.

**5**. The word contributes 3 and the position contributes 2. The first coordinate would be −1.

## Audit the vocabulary contract in the lab

The IDs are `[2, 3, 2, 0]`. The fallback in `vocab.get(t, 1)` reserves row 1 for unknown words. Row 0 denotes padding. Both are valid integer lookups, though they serve different purposes. `nn.Embedding(4, 8)` accepts indices 0 through 3 and retrieves eight coordinates per occurrence. The four position indices also fit their table.

`ids.eq(0)[:, None]` expands the padding test to a column that can cover all eight coordinates. The assertion checks the last combined vector. It says nothing about whether a later attention layer will assign weight to a padded key. Supply an appropriate attention mask there as well. A sentence longer than four positions would require an explicit length policy for this toy table.

## Count the gradients sent to repeated rows

Make every token contribute the sum of its embedding coordinates to one scalar loss. Predict which lookup rows receive a gradient of two, one or zero. Include one unknown token and a padding ID.

```python
import torch

table = torch.nn.Embedding(5, 2, padding_idx=0)
ids = torch.tensor([2, 1, 2, 0, 4])
table(ids).sum().backward()
grad = table.weight.grad
print(grad.tolist())
expected = torch.tensor([0., 1., 2., 0., 1.])
torch.testing.assert_close(grad[:, 0], expected)
torch.testing.assert_close(grad[:, 1], expected)
```

Every selected coordinate has local derivative one. Row 2 participates twice and receives two additions in each coordinate. Row 3 is absent. Row 0 is present but its embedding gradient is suppressed by `padding_idx`. The unknown row receives a normal update. With a contextual loss the two occurrences could supply very different gradient vectors, still added into the same parameter row.

## Diagnose a vocabulary migration

A new tokenizer assigns “go” ID 1 and “now” ID 2. The original checkpoint used the reverse mapping. Table sizes match, and loading succeeds. Describe a test that detects the swap and a repair when the token set is otherwise unchanged.

> Test the entire text-to-vector path on known words. Decide which row should occupy each new index.

### Worked solution

Keep a small set of reference strings and the embedding vectors returned by the previous pipeline before position addition. Compare token boundaries and the vectors for the same text. Permute the embedding rows so each new ID retrieves its original token’s vector. Apply the same vocabulary permutation to any separate output projection and bias indexed by token, preserving tied weights. Verify special tokens independently. If token boundaries have changed, a row permutation alone cannot recover the original behavior.
