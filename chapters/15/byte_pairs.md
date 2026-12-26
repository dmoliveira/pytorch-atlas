# How can a tokenizer learn a word without losing unfamiliar text?

A language model needs a finite collection of input symbols. Storing every possible word would make rare names, code and new spellings difficult to handle. Starting with individual bytes provides a small universal base for UTF-8 text. Frequent runs of bytes can then acquire shorter representations without taking away the ability to spell unusual inputs.

Byte-pair encoding, BPE, builds that vocabulary by repeatedly replacing a frequent adjacent pair with one new token. Initially each token ID from 0 through 255 denotes its own byte. A newly learned ID stores the concatenation of its two component byte strings. Training discovers ordered merge rules. Encoding a later message reuses the learned rules in their prescribed order.

Karpathy’s minbpe makes the distinction between training, encoding and decoding easy to study. Here we use one unsegmented sequence. Larger tokenizers may also divide text into chunks before merging, treat some tokens specially or use a different normalization policy. Those choices belong to the model’s input contract.

## Perform three merges on a paper strip

Use the ASCII string `banana`. Write learned IDs as X, Y and Z for readability. In the first round both `an` and `na` occur twice. Break the tie by selecting the pair that appears first. Recount after each round because a replacement changes neighboring pairs.

| Round | Pair chosen | New spelling | Remaining sequence |
| --- | --- | --- | --- |
| Start | None | None | b a n a n a |
| 1 | a, n | X = an | b X X a |
| 2 | b, X | Y = ban | Y X a |
| 3 | Y, X | Z = banan | Z a |

After round one, every remaining pair occurs once. The later rounds illustrate what would happen if the budget allowed singleton merges. The baseline program stops earlier when a pair occurs fewer than twice. Learning a token used only once can shorten the training sequence but give little benefit elsewhere.

Decoding `Z a` concatenates the bytes for `banan` and `a`. No guess about a word boundary is necessary. A learned byte token can end partway through a multibyte character, so join the bytes first and decode the complete string once.

### Quick check

Encode `ananan` using only the first rule `an → X`. How many tokens remain?

> Scan left to right and advance two positions whenever the pair matches.

**3**. All three pairs are disjoint and each becomes X. Decoding concatenates their spellings to recover the six original bytes.

## Follow the vocabulary through the orbit example

The training loop counts adjacent pairs with `zip(ids, ids[1:])`. This counts overlapping candidates. The separate `merge` function advances by two on a match, ensuring a source token participates in at most one replacement during a pass. Its return value becomes the input to the next count.

The first learned ID, 256, spells `or`. Three more rounds grow it to `orbit` at ID 259. Later rules include a leading space. The message begins directly with the word, so the encoding starts with 259, followed by the space byte and four bytes of the orange emoji. The byte fallback handles that symbol despite its absence from training. The round-trip assertion checks the whole message.

## Make a merge cross a character boundary

Use the two-letter string `éa`. Create a token that begins at the second byte of the first character and extends into the following character. Test whether decoding each token independently preserves the original string.

```python
text = "éa"
raw = text.encode("utf-8")
spell = {i: bytes([i]) for i in range(256)}
spell[256] = raw[1:]
ids = [raw[0], 256]
separate = "".join(spell[i].decode("utf-8", errors="replace") for i in ids)
joined = b"".join(spell[i] for i in ids).decode("utf-8")
print(list(raw), separate, joined)
assert list(raw) == [195, 169, 97]
assert separate != text and joined == text
```

The first token ends with an incomplete UTF-8 sequence. The next starts with a continuation byte. Independent decoding inserts replacement characters. The concatenated bytes reconstruct the accent exactly. This matters for streaming output as well. A decoder may need to retain an incomplete byte prefix until the next generated token arrives.

## Compare token budgets fairly

Two tokenizers encode the same 1,200-byte document in 400 and 600 tokens. Their models report mean negative log likelihoods of 2.1 and 1.6 nats per token. Which assigns a smaller total coding cost to the given token sequences? Express both costs per input byte and state a comparison condition.

> Multiply the average cost by the number of scored tokens before dividing by a common raw length.

### Worked solution

The first costs 840 nats, or 0.70 per byte. The second costs 960 nats, or 0.80 per byte. The lower per-token number belonged to the longer sequence. Compare exactly the same raw text with a consistent policy for start markers, end markers and context resets. These calculations score the particular deterministic tokenizations. Other segmentations of the same bytes could have different probabilities.
