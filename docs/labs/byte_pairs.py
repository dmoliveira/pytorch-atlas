"""Build a reversible byte-pair tokenizer

A tokenizer needs a way to represent a word it has never seen. Start with all 256 byte values. Repeatedly replace the most frequent adjacent pair in a training stream with a new symbol. Its byte spelling is the concatenation of the two original spellings.

At inference, replay the learned rules in their original order. Never count new pairs on the test string. This compact variant treats spaces like any other byte and has no special tokens or language-specific splitting. A token can end inside a multibyte character. Join all the bytes before decoding as UTF-8.

Can this vocabulary round-trip an unseen orange emoji without learning a special token for it?

Yes. The four UTF-8 bytes of the orange are 240, 159, 141 and 138. The initial vocabulary already represents each of them. Decode after concatenating them.

Set the training text to aaaa and the merge budget to one. Compare the number of overlapping pair occurrences with the number of replacements.

The adjacent pair aa occurs at offsets zero, one and two. The left-to-right pass consumes non-overlapping pairs, so it performs two replacements. The stream shrinks to two symbols.

What is needed to tokenize a new message consistently?|The same ordered merge rules|Fresh pair counts from the message|A list of every possible word

The rules determine which spans are combined first and fix their integer IDs. The original bytes cover any remaining text.

Andrej Karpathy · minbpe|https://github.com/karpathy/minbpe
"""

from collections import Counter


def merge(ids, pair, token):
    out, i = [], 0
    while i < len(ids):
        if tuple(ids[i : i + 2]) == pair:
            out.append(token)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


spell = {i: bytes([i]) for i in range(256)}
training = "orbit orbits orbiting coral orbits"
budget = 7
ids = list(training.encode())
rules = []
for token in range(256, 256 + budget):
    pair, count = Counter(zip(ids, ids[1:])).most_common(1)[0]
    if count < 2:
        break
    spell[token] = spell[pair[0]] + spell[pair[1]]
    rules.append((pair, token))
    before = len(ids)
    ids = merge(ids, pair, token)
    print(token, spell[token], "count", count, "replacements", before - len(ids))

message = "orbit 🍊"
encoded = list(message.encode())
for pair, token in rules:
    encoded = merge(encoded, pair, token)
decoded = b"".join(spell[i] for i in encoded).decode()
print(encoded, decoded)
assert message == decoded and len(encoded) <= len(message.encode())
