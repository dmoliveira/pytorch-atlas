"""Fine-tune a tiny BERT head

Hugging Face Transformers separates architecture configuration from weights. This offline lab starts a miniature BERT classifier from random weights to rehearse the mechanics of fine-tuning. It has no pretrained language knowledge.

Token 2 stands in for a classification sentinel. Reserve zero for padding and pass a keep mask. Freeze the encoder and fit the classification head. For actual transfer, use a compatible pretrained checkpoint and tokenizer, then compare frozen and unfrozen validation results.

For the two input rows, how many tokens in each row should the keep mask mark active? What shape should the classification logits have?

The first row has three nonzero IDs and the second has four. Each sequence gets two class logits, giving shape [2, 2]. The attention mask passes one for a real token and zero for padding.

Count trainable parameters before and after freezing. Why can the small head struggle on random features?

The two-class head has 16 × 2 + 2 = 34 parameters. Random contextual features may carry little useful class signal. A successful forward pass alone says nothing about language understanding.

What does BertConfig supply?|Architecture settings|Pretrained knowledge|Training examples

Constructing from configuration initializes fresh parameters. Loading weights is a separate operation.

Hugging Face · BERT for sequence classification|https://huggingface.co/docs/transformers/model_doc/bert#transformers.BertForSequenceClassification
"""

import torch
from transformers import BertConfig, BertForSequenceClassification

torch.manual_seed(7)
cfg = BertConfig(
    vocab_size=24,
    hidden_size=16,
    num_hidden_layers=1,
    num_attention_heads=2,
    intermediate_size=32,
    num_labels=2,
)
model = BertForSequenceClassification(cfg)
model.bert.requires_grad_(False).eval()
ids = torch.tensor([[2, 5, 3, 0], [2, 9, 7, 3]])
opt = torch.optim.AdamW(model.classifier.parameters(), lr=0.01)
for _ in range(4):
    out = model(
        input_ids=ids, attention_mask=ids.ne(0).long(), labels=torch.tensor([0, 1])
    )
    opt.zero_grad()
    out.loss.backward()
    opt.step()
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(out.logits.detach(), trainable)
assert trainable == 34 and torch.isfinite(out.logits).all()
