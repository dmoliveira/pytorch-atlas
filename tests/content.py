"""Check the static teaching materials without importing PyTorch."""

import json
import re
from pathlib import Path

docs = Path(__file__).resolve().parents[1] / "docs"
course = json.loads((docs / "course.json").read_text())
outputs = json.loads((docs / "results.json").read_text())
ids = {lab["id"] for m in course for lab in m["lessons"]}
assert len(course) >= 12 and len(ids) == 4 * len(course) and ids == set(outputs)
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
            assert lab["credit"] and lab["predict"]
            workbook = "".join("".join(cell["source"]) for cell in notebook["cells"])
            assert (
                lab["credit"] in workbook
                and lab["predict"] in workbook
                and lab["ref"] in workbook
            )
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
for stem in ("descent", "kernels", "attention"):
    for fmt in ("mp4", "webm"):
        assert (docs / f"media/{stem}.{fmt}").stat().st_size > 10000
    assert (docs / f"media/{stem}.vtt").read_text().count("-->") == 4
print(
    f"{len(ids)} recorded outputs, {len(course)} notebooks, lesson metadata and 3 caption tracks checked"
)
