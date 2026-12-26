"""Train the studies, pack PyTorch tensors and capture independent browser test cases.

Run: python examples/export_models.py runs/browser
The destination must be new. We write data only, never a pickled Python model.
"""

import argparse
import json
import math
from pathlib import Path

import character_gpt as language
import digit_robustness as digits
import torch


def write_json(path, data):
    with path.open("x") as file:
        json.dump(data, file, ensure_ascii=False, separators=(",", ":"))
        file.write("\n")


class Tensors:
    """Concatenate little-endian float32 tensors. Offsets are in floats, not bytes."""

    def __init__(self):
        self.data = bytearray()
        self.layout = {}

    def add(self, model, prefix=""):
        for key, tensor in model.state_dict().items():
            name = prefix + key
            assert name not in self.layout and torch.isfinite(tensor).all()
            assert tensor.dtype == torch.float32
            self.layout[name] = [len(self.data) // 4, list(tensor.shape)]
            array = tensor.detach().cpu().numpy().astype("<f4", copy=False)
            self.data.extend(array.tobytes(order="C"))

    def write(self, folder, name, **options):
        write_json(
            folder / f"{name}.json",
            dict(format="float32-le-v1", tensors=self.layout, **options),
        )
        with (folder / f"{name}.bin").open("xb") as out:
            out.write(self.data)
        print(name, len(self.data) // 4, "parameters", flush=True)


def numbers(tensor):
    return [round(x, 7) for x in tensor.flatten().tolist()]


def export(folder):
    folder.mkdir(parents=True, exist_ok=False)
    models = folder / "models"
    models.mkdir()
    gallery = Tensors()
    checks = {"digits": {}, "language": {}}

    @torch.no_grad()
    def digit_snapshot(model, seed, augmented, images):
        # Match all three shifts, including clipped edge pixels.
        key = f"{seed}.{'augmented' if augmented else 'original'}"
        gallery.add(model, key + ".")
        batch = torch.cat(
            [digits.slide(images, torch.full((len(images),), dx)) for dx in (-1, 0, 1)]
        )
        checks["digits"][key] = dict(
            logits=numbers(model(batch)),
            feature=numbers(model[:2](images[:1])[0, 0]),
        )

    report = digits.study(on_fit=digit_snapshot)
    gallery.write(models, "digits")
    write_json(folder / "digit-study.json", report)

    @torch.no_grad()
    def gpt_snapshot(model, alphabet, prompts):
        weights = Tensors()
        weights.add(model)
        width = model.tokens.embedding_dim
        heads = model.blocks[0].heads
        weights.write(
            models,
            "language",
            alphabet=alphabet,
            width=width,
            heads=heads,
            depth=len(model.blocks),
            context=model.positions.num_embeddings,
        )
        checks["language"]["logits"] = []
        for i, prompt in enumerate(prompts):
            # Compare the unscaled next-token distribution before filtering controls.
            ids = torch.tensor([[alphabet.index(c) for c in language.START + prompt]])
            checks["language"]["logits"].append(numbers(model(ids)[0, -1]))
            if i == 0:
                attention = []
                x = model.tokens(ids) + model.positions(torch.arange(ids.size(1)))
                for block in model.blocks:
                    q, k, _ = block.qkv(block.norm1(x)).chunk(3, dim=-1)
                    q, k = (
                        z.view(1, -1, heads, width // heads).transpose(1, 2)
                        for z in (q, k)
                    )
                    scores = (q[:, :, -1:] @ k.transpose(-2, -1)) / math.sqrt(
                        width // heads
                    )
                    attention.append(numbers(scores.softmax(-1)))
                    x = block(x)
                checks["language"]["attention"] = attention

    report = language.run(on_fit=gpt_snapshot)
    write_json(folder / "character-study.json", report)
    write_json(folder / "model-reference.json", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    export(parser.parse_args().folder)
