"""Freeze a model snapshot

Write snapshot(model) to return an independent dictionary of detached PyTorch state tensors on the CPU. Include buffers. After another training update or an edit to your snapshot, the other side must stay unchanged. Preserve tensor names and the model’s training mode.

A state dictionary includes more than named parameters. A detached tensor can still alias the same storage.

state_dict includes running statistics and counters from batch normalization. Converting an existing CPU tensor to the CPU can leave it sharing storage. A final clone owns a separate allocation. This snapshot covers model state, while resuming optimizer updates would also require optimizer state.
"""

import torch


def snapshot(model):
    return {name: t.detach().cpu().clone() for name, t in model.state_dict().items()}


def check(fn):
    m = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.BatchNorm1d(2))
    m.eval()
    saved = fn(m)
    assert not m.training and saved.keys() == m.state_dict().keys(), (
        "Keep module mode, buffers and parameter names."
    )
    assert all(t.device.type == "cpu" and not t.requires_grad for t in saved.values())
    with torch.no_grad():
        m[1].running_var.fill_(4)
        m[0].weight.fill_(8)
    torch.testing.assert_close(saved["1.running_var"], torch.ones(2))
    assert not torch.all(saved["0.weight"] == 8)
    saved["0.weight"].zero_()
    torch.testing.assert_close(m[0].weight, torch.full((2, 3), 8.0))
    assert len(fn(torch.nn.ReLU())) == 0


if __name__ == "__main__":
    check(snapshot)
    print("Reference checks passed for snapshot.")
