# Train a miniature language model

A decoder fits its training strings almost perfectly. It then loses to a bigram table on new combinations of familiar symbols. Can it learn the rule that generated the strings?

## Separate facts from a rule

Use eight symbols numbered zero through seven. Each string starts with a symbol `s` and advances by a fixed step `d` chosen from one through four. Wrap around at eight. For example, `s = 6` and `d = 3` give `6, 1, 4, 7, 2`. The first symbol alone leaves four possible successors. Once the next symbol arrives, the last two determine every later one.

Split by the pair `(s, d)`. For each start, reserve one step for validation and another for a final evaluation. Use the other two steps for training. Each pair generates three strings of lengths five, seven and nine. This produces 48 training strings, 24 validation strings and 24 reserved strings. The split deliberately removes some combinations from training.

The validation set gives each start a particular step. A rule that memorized the split could exploit that choice. Our analytical baseline uses the grammar alone. It assigns a probability of one quarter to each possible first successor and then predicts the next token exactly from the two previous tokens.

## Compare a table, a decoder and the grammar

The bigram table counts adjacent symbol pairs in the training strings. Add one to each count, then normalize along the next-symbol axis. The decoder uses a learned token table, position embeddings, one causal attention block with four heads and an eight-class output.

Pad the shorter strings with ID eight. Shift each input by one position to form its targets. Exclude padding from both the attention keys and the loss. The long strings supply more target tokens than short ones, so average the negative log probabilities over real targets. The code changes the fourth input and checks that the first three outputs stay fixed.

```python
import torch
from torch import nn
from torch.nn import functional as F

PAD = 8


def sequences():
    train, valid = [], []
    for start in range(8):
        for step in range(1, 5):
            if step == (start + 1) % 4 + 1:
                continue  # Reserved for a later, frozen evaluation.
            split = valid if step == start % 4 + 1 else train
            for length in (5, 7, 9):
                row = [(start + step * i) % 8 for i in range(length)]
                split.append(row + [PAD] * (9 - length))
    return torch.tensor(train), torch.tensor(valid)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(9, 16, padding_idx=PAD)
        self.position = nn.Embedding(8, 16)
        self.block = nn.TransformerEncoderLayer(16, 4, 32, dropout=0, batch_first=True)
        self.head = nn.Linear(16, 8)

    def forward(self, tokens):
        positions = torch.arange(tokens.shape[1])
        hidden = self.words(tokens) + self.position(positions)
        future = positions[None, :] > positions[:, None]
        return self.head(
            self.block(hidden, src_mask=future, src_key_padding_mask=tokens == PAD)
        )


def study():
    torch.set_num_threads(1)
    torch.manual_seed(51)
    train, valid = sequences()
    x, y = train[:, :-1], train[:, 1:]
    model = Decoder().double()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(180):
        opt.zero_grad()
        loss = F.cross_entropy(model(x).transpose(1, 2), y, ignore_index=PAD)
        loss.backward()
        opt.step()
    count = torch.ones(8, 8, dtype=torch.float64)
    keep = y != PAD
    count += torch.bincount(8 * x[keep] + y[keep], minlength=64).view(8, 8)
    probs = count / count.sum(1, keepdim=True)

    prefix, target = valid[:, :-1], valid[:, 1:]
    with torch.inference_mode():
        model.eval()
        train_loss = F.cross_entropy(model(x).transpose(1, 2), y, ignore_index=PAD)
        print("Training nats per token", round(train_loss.item(), 4))
        logits = model(prefix)
        changed = prefix.clone()
        changed[:, 3] = (changed[:, 3] + 1) % 8
        torch.testing.assert_close(model(changed)[:, :3], logits[:, :3])
        net_loss = F.cross_entropy(
            logits.transpose(1, 2), target, ignore_index=PAD, reduction="none"
        )
        bigram_loss = -probs[prefix.clamp_max(7), target.clamp_max(7)].log()
        # With two known symbols the analytical rule recovers the step.
        rule = (2 * prefix[:, 1:] - prefix[:, :-1]) % 8
        assert torch.equal(
            rule[target[:, 1:] != PAD], target[:, 1:][target[:, 1:] != PAD]
        )
        oracle_loss = torch.zeros_like(net_loss)
        oracle_loss[:, 0] = torch.log(torch.tensor(4.0, dtype=net_loss.dtype))
        positions = torch.arange(prefix.size(1))
        assert int((target != PAD).sum()) == 144
        groups = [positions == 0, positions == 1, positions >= 2, positions >= 0]
        rows = []
        for name, group in zip(["First", "Second", "Later", "All"], groups):
            active = (target != PAD) & group
            values = [
                t[active].mean().item() for t in (bigram_loss, net_loss, oracle_loss)
            ]
            rows.append([name, *values])
    answer = rows[3][2] - rows[3][3]
    return rows, answer
```

Mean negative log likelihood (nats per token) · Lower is better

| Target position | Bigram | Decoder | Grammar |

## Diagnose confident mistakes

The decoder reaches a training loss of about 0.1166 nats per token. The recorded validation loss is 5.7593, much worse than the bigram’s 2.0036. Different CPU implementations can shift the decoder’s last few digits. The decoder can infer which step is common for a particular starting symbol in training. The held-out steps break that association. Check this explanation by looking at the first predicted distribution for each start.

There are 144 validation targets. The first predictions contribute 24 terms of `log(4)` to the grammar model’s loss. Every later target contributes zero. Dividing by 144 gives about 0.2310 nats per token. Averaging the three position groups equally would give a different number because they contain different counts.

The displayed loss uses the actual prefix at each position. During generation, the model has to live with its own earlier decisions. Give it the first two symbols, then feed each prediction back in. Compare the first mistake with the first incorrect symbol in the teacher-forced run.

## Measure the gap to the rule

How many additional nats per token does the decoder spend compared with the grammar on all validation targets? Round to three decimal places.

> Use the All row. Subtract the grammar model’s negative log likelihood from the decoder’s.

**5.528** nats per token. Subtracting `0.2310` from `5.7593` gives `5.5283` using the table. The program subtracts the unrounded losses before rounding once. Both calculations give the same answer to three places. The large positive gap indicates that the decoder assigned low probabilities to the observed targets.

## Generate a training example by hand

Choose a start and step from the training split. Write one string of each length. Mark the input, shifted targets and padding locations for the shortest string.

Compute the grammar model’s loss for each length before pooling. Compare the mean of the three string losses with the token-weighted mean and explain the difference.

## Check the split and the mask

List all allowed pairs and verify that no pair crosses the training, validation or reserved boundary. Verify the number of usable targets in each split. Draw the attention mask for a five-symbol string padded to length nine.

Alter a future symbol, then change an ignored label. Check that the earlier distribution and the loss on the unchanged valid labels remain stable.

## Rebuild the frequency baseline

Print a row of the bigram table before and after smoothing. Identify an absent transition and calculate its probability. Try a smaller pseudocount and trace how it changes the validation loss of rare transitions.

Compare the first-token distribution with the known grammar. Show the difference between predicting from the last symbol alone and recovering the step from a pair of symbols.

## Vary the decoder’s context

Train one model with the full causal prefix and another that can read only the current and previous symbol. Keep the embeddings, initialization and training budget fixed. If you remove position embeddings, run that change separately.

Plot training and validation loss by update. Compare the first and later target groups to see whether the shorter context changes the tendency to memorize the start.

## Generate continuations

Start each decoder with two symbols from a validation string. Generate to the target length using the most likely token at each step. Report both token accuracy and exact suffix accuracy.

Collect one sequence where an early mistake leads to a new consistent step. Compare its prefix probabilities with those under the original teacher-forced input.

## Test a new combination

Freeze the training recipe and evaluate the reserved pairs. Compare both neural variants against the table and grammar rule. Specify the number of targets and the number of complete strings.

Ask a peer to reproduce a failure using only the seed, starting pair and checkpoint. Include a second test on longer strings if you adapt the position table to support them.
