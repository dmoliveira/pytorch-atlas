"""Check the static teaching materials without importing PyTorch."""

import json
import re
from pathlib import Path

docs = Path(__file__).resolve().parents[1] / "docs"
course = json.loads((docs / "course.json").read_text())
outputs = json.loads((docs / "results.json").read_text())
ids = {lab["id"] for m in course for lab in m["lessons"]}
assert len(course) >= 28 and len(ids) == 4 * len(course) and ids == set(outputs)
assert {p.stem for p in (docs / "notebooks").glob("*.ipynb")} == {
    f"{n:02}" for n in range(1, len(course) + 1)
}
assert (
    [m["lessons"][0]["id"] for m in course[:12]]
    == "shapes autograd tables regression baseline kernels spectrum factors tokens devices sampler sweep".split()
)
for i, m in enumerate(course, 1):
    notebook = json.loads((docs / "notebooks" / f"{i:02}.ipynb").read_text())
    assert notebook["nbformat"] == 4 and len(m["lessons"]) == 4
    source = "\n".join(
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
    )
    for lab in m["lessons"]:
        slug = lab["id"]
        assert lab["code"] in source, slug
        if i > 12:
            assert m["guide"]["prerequisite"] in ids
            assert (
                docs / "assets" / "editions" / (m["guide"]["art"] + ".webp")
            ).stat().st_size > 30000
            assert lab["credit"] and lab["predict"] and lab["resolution"]
            workbook = "".join("".join(cell["source"]) for cell in notebook["cells"])
            assert (
                lab["credit"] in workbook
                and lab["predict"] in workbook
                and lab["ref"] in workbook
            )
            assert lab["resolution"] in workbook, slug
            assert "assert" in lab["code"], slug
        if slug in {"streams", "parallel", "faiss_search"}:
            assert f"%%writefile atlas_{slug}.py" in source
            assert f"sys.executable, 'atlas_{slug}.py'" in source
            assert "result.check_returncode()" in source
        assert len(set(lab["choices"])) == 3
        assert lab["ref"].startswith("https://")
        assert outputs[slug].strip() and not re.search(
            r"/Users/|Traceback|FAILED|/home/|[A-Za-z]:\\\\", outputs[slug]
        ), slug
films = (
    "descent",
    "kernels",
    "attention",
    "byte_pairs",
    "kernel_map",
    "gcn",
    "posterior",
)
for stem in films:
    for fmt in ("mp4", "webm"):
        assert (docs / f"media/{stem}.{fmt}").stat().st_size > 10000
    assert (docs / f"media/{stem}.vtt").read_text().count("-->") == 4
print(
    f"{len(ids)} recorded outputs, {len(course)} notebooks, lesson metadata and {len(films)} caption tracks checked"
)

digits = json.loads((docs / "digit-study.json").read_text())
assert len(digits["images"]) == len(digits["labels"]) == 12
assert digits["test_size"] == 450 and digits["offsets"] == [-1, 0, 1]
assert {(r["augmented"], r["seed"]) for r in digits["rows"]} == {
    (a, s) for a in (True, False) for s in (17, 31, 53)
}
for row in digits["rows"]:
    assert len(row["correct"]) == len(row["predictions"]) == 3
    for offset in row["predictions"]:
        assert len(offset) == 12 and all(0 <= n <= 9 for n in offset)
for img in digits["images"]:
    assert len(img) == 8 and all(
        len(row) == 8 and all(0 <= n <= 16 for n in row) for row in img
    )
first = digits["rows"][0]["correct"]
assert all(f"{v / digits['test_size']:.3f}" in outputs["lenet"] for v in first[1:])
study = json.loads((docs / "character-study.json").read_text())
assert len(study["completions"]) == study["validation"] == 36
assert (
    study["history"][0]["step"] == 0
    and study["history"][-1]["step"] == study["steps"] == 400
)
assert len({c["prompt"] for c in study["completions"]}) == 36
assert study["history"][-1]["sample"] == study["completions"][0]["generated"]
assert sum(c["target"] == c["generated"] for c in study["completions"]) == 34
assert study["history"][-1]["validation"] < study["bigram"]
print("Paired digit trials, all saved predictions and GPT training history checked")
