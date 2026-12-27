"""Check the static teaching materials without importing PyTorch."""

import json
import re
from pathlib import Path

docs = Path(__file__).resolve().parents[1] / "docs"
course = json.loads((docs / "course.json").read_text())
outputs = json.loads((docs / "results.json").read_text())
recordings = json.loads((docs / "experiment-results.json").read_text())
ids = {lab["id"] for m in course for lab in m["lessons"]}
assert set(recordings) == ids
for slug, text in recordings.items():
    assert text.strip() and not re.search(
        r"/Users/|/private/|/tmp/|Traceback|FAILED|/home/|[A-Za-z]:\\", text
    ), slug
assert len({lab["predict"] for m in course for lab in m["lessons"]}) == len(ids)
assert len(course) >= 28 and len(ids) == 4 * len(course) and ids == set(outputs)
assert {p.stem for p in (docs / "notebooks").glob("*.ipynb")} == {
    f"{n:02}" for n in range(1, len(course) + 1)
}
assert (
    [m["lessons"][0]["id"] for m in course[:12]]
    == "shapes autograd tables regression baseline kernels spectrum factors tokens devices sampler sweep".split()
)
assert (
    {p.name for p in (docs / "exercises").glob("*.py")}
    == {p.name for p in (docs.parent / "solutions").glob("*.py")}
    == {f"{n:02}.py" for n in range(1, len(course) + 1)}
)
assert len({m["challenge"]["name"] for m in course}) == len(course)
programs = set()
cases = set()
questions = set()
variants = set()
hints = set()
repairs = set()
workshops = set()
applications = set()
for i, m in enumerate(course, 1):
    notebook = json.loads((docs / "notebooks" / f"{i:02}.ipynb").read_text())
    assert notebook["nbformat"] == 4 and len(m["lessons"]) == 4
    assert m["project"] and (docs.parent / "workshops" / f"{i:02}.md").is_file()
    restricted = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if "requires-apple-silicon" in cell["metadata"].get("tags", [])
    ]
    assert len(restricted) == int(i == 10)
    if restricted:
        assert (
            "import coremltools" in restricted[0]
            and "ATLAS_COREML" not in restricted[0]
        )
    source = "\n".join(
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
    )
    workbook = "".join("".join(cell["source"]) for cell in notebook["cells"])
    challenge = m["challenge"]
    starter = (docs / "exercises" / f"{i:02}.py").read_text()
    answer = (docs.parent / "solutions" / f"{i:02}.py").read_text()
    last_cell = "".join(notebook["cells"][-2]["source"])
    assert challenge["stub"] in last_cell and last_cell in starter
    assert challenge["prompt"] in workbook and challenge["prompt"] in starter
    assert challenge["answer"] in workbook and challenge["answer"] in answer
    assert challenge["answer"] not in starter and challenge["answer"] not in source
    assert "def check(fn)" in starter
    for lab in m["lessons"]:
        slug = lab["id"]
        assert lab["code"] in source, slug
        chapter = lab["chapter"]
        for part in chapter.values():
            assert all(value in workbook for value in part.values()), slug
        program = chapter["experiment"]["code"]
        assert (
            program in source and program != lab["code"] and program not in programs
        ), slug
        programs.add(program)
        case = chapter["challenge"]["text"]
        assert case not in cases and case != lab["exercise"], slug
        cases.add(case)
        assert chapter["worked"]["question"] != lab["question"]
        assert chapter["challenge"]["solution"] not in source
        assert len(chapter["walkthrough"]["text"].split()) >= 70, slug
        question = chapter["worked"]["question"]
        assert question not in questions, slug
        questions.add(question)
        review = lab["review"]
        variant = review["variant"]
        assert variant["question"] not in variants, slug
        variants.add(variant["question"])
        assert review["setup"] in workbook and lab["question"] in workbook, slug
        for card, cues in ((lab, review["hints"]), (variant, variant["hints"])):
            assert len(card["choices"]) == 3 and len(cues) == 2, slug
            assert all(c in workbook for c in card["choices"]), slug
            assert card["question"] in workbook and card["why"] in workbook, slug
            assert all(c in workbook for c in cues), slug
            hints.update(cues)
        repair = lab["repair"]
        assert repair["title"] not in repairs and repair["title"] in workbook, slug
        repairs.add(repair["title"])
        assert repair["code"] in source and repair["prompt"] in workbook, slug
        assert repair["code"].splitlines()[repair["line"]].endswith("  # edit")
        for option in repair["options"]:
            assert option["line"] in workbook and option["reason"] in workbook, slug
        case = lab["workshop"]
        assert case["title"] not in workshops and case["title"] in workbook, slug
        workshops.add(case["title"])
        assert case["code"] in source and case["code"] != program, slug
        assert case["text"] in workbook and case["hint"] in workbook, slug
        assert "--reveal" in case["code"], slug
        prompt_at = workbook.index(case["task"]["text"])
        attempt_at = workbook.index("# Record your prediction for", prompt_at)
        assert attempt_at < workbook.index(case["solution"], prompt_at), slug
        assert case["solution"] in workbook and case["solution"] not in source, slug
        assert all(
            value in workbook
            for part in ("theory", "plan", "task", "interpretation")
            for value in case[part].values()
        ), slug
        assert len(case["rows"]) >= 3
        assert all(
            len(row) == len(case["labels"]) for row in [*case["rows"], case["probe"]]
        )
        assert 0 < case["target"] < len(case["labels"])
        if slug in {"faiss_search", "parallel"}:
            assert f"%%writefile atlas_{slug}_workshop.py" in source
            assert f"sys.executable, 'atlas_{slug}_workshop.py'" in source
        if "views" in case:
            assert "axis.imshow(grid" in source
            assert "views" in case["code"]
            assert all(
                len(grid) >= 2 and all(len(row) == len(grid[0]) for row in grid)
                for grid in case["views"].values()
            ), slug
        problem = lab["application"]
        assert (
            problem["title"] in workbook and problem["title"] not in applications
        ), slug
        applications.add(problem["title"])
        assert problem["text"] in workbook and problem["code"] in source, slug
        assert (
            problem["solution"] in workbook and problem["solution"] not in source
        ), slug
        assert len(problem["steps"]) == 2, slug
        for step in problem["steps"]:
            assert all(
                step[key] in workbook for key in ("label", "question", "hint")
            ), slug
        assert workbook.index(problem["steps"][1]["question"]) < workbook.index(
            problem["solution"]
        ), slug
        figure = lab["figure"]
        assert f"#lesson/{slug}/figure)" in workbook, slug
        assert figure["prompt"] in workbook and figure["title"] in workbook
        path, line = figure["source"].split("#L")
        script = docs.parent / "scripts" / "figures" / path
        assert script.read_text().splitlines()[int(line) - 1].startswith("@figure(")
        assert (docs / "labs" / lab["file"]).is_file()
        if slug == "tiny_bert":
            assert outputs[slug].count("tensor(") == 1 and outputs[slug].endswith("34")
        assert len(lab["predict"]) > 35 and lab["predict"] in workbook, slug
        assert len(lab["resolution"]) > 60 and lab["resolution"] in workbook, slug
        assert lab["credit"] and f"[{lab['credit']}]({lab['ref']})" in workbook, slug
        if i > 12:
            assert m["guide"]["prerequisite"] in ids
            assert (
                docs / "assets" / "editions" / (m["guide"]["art"] + ".webp")
            ).stat().st_size > 30000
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
assert len(programs) == len(cases) == len(questions) == len(workshops) == len(ids)
assert len(applications) == len(ids)
assert len(variants) == len(ids) and len(hints) == 4 * len(ids)
print(f"{2 * len(variants)} review questions and {len(hints)} targeted hints checked")
print(f"{len(applications)} application problems checked against the notebooks")
print(f"{len(workshops)} workshops checked against the notebooks")
print(f"{len(repairs)} debugging starters and their proposed repairs checked")
print(f"{len(cases)} chapter and notebook pairs with distinct experiments checked")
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

# Project sources, programs, workbooks and measured tables must agree.
project_data = (
    (docs / "projects.js").read_text().split("export const projects = ", 1)[1]
)
projects = json.loads(project_data.rstrip().removesuffix(";"))
project_ids = {p["id"] for p in projects}
measurements = json.loads((docs.parent / "projects/results.json").read_text())
assert len(projects) == len(project_ids) == 8 and project_ids == measurements.keys()
for extension in ("py", "ipynb"):
    assert {p.stem for p in (docs / "projects").glob("*." + extension)} == project_ids
for p in projects:
    project = docs / "projects" / p["id"]
    notebook = json.loads(project.with_suffix(".ipynb").read_text())
    assert notebook["nbformat"] == 4
    body = "\n".join("".join(c["source"]) for c in notebook["cells"])
    assert project.with_suffix(".py").read_text() in body
    assert p["rows"] == measurements[p["id"]] and len(p["steps"]) == 6
    assert set(p["lessons"]) <= ids and all(
        f"#lesson/{key}" in body for key in p["lessons"]
    )
    for step in [p["design"], p["lab"], p["analysis"], *p["steps"]]:
        assert step["title"] in body and step["text"] in body
    assert p["check"]["hint"] in body and p["check"]["solution"] in body
    assert body.index(p["check"]["prompt"]) < body.index(p["check"]["solution"])
print(f"{len(projects)} project workbooks, scripts and measurement tables checked")

# Check the authored guide links against the published routes and repository files.
site = "https://dmoliveira.github.io/pytorch-atlas/"
paths = {m["guide"]["art"] for m in course if "guide" in m}
routes = {
    "",
    "classics",
    "library",
    "library/workshop",
    "library/apply",
    *(
        f"lesson/{lab['id']}/apply"
        for m in course
        for lab in m["lessons"]
    ),
    *(f"lesson/{lab['id']}/workshop" for m in course for lab in m["lessons"]),
    *(
        f"library/{part}"
        for part in (
            "worked",
            "figure",
            "lab",
            "walkthrough",
            "experiment",
            "debug",
            "challenge",
            "quiz",
        )
    ),
    "play",
    "progress",
    "practice",
    "exercises",
    *(f"exercise/{i + 1:02}" for i in range(len(course))),
    *(f"practice/{i + 1:02}" for i in range(len(course))),
    "projects",
    *(f"project/{slug}" for slug in project_ids),
    "study/digits",
    "live/digits",
    "live/language",
    "live/train",
    "live/train/spirals,12,0.1,0.001,250,3d,-33,train",
    "study/language",
    *(f"lesson/{slug}" for slug in ids),
    *(
        f"lesson/{slug}/{part}"
        for slug in ids
        for part in (
            "idea",
            "worked",
            "figure",
            "lab",
            "walkthrough",
            "experiment",
            "challenge",
            "quiz",
            "debug",
        )
    ),
    *(f"play/{m['demo']}" for m in course),
    *(f"classics/{art}" for art in paths),
}
checked = set()
for page in docs.parent.glob("*.md"):
    body = page.read_text()
    for target in re.findall(r"\]\(([^)\s]+)\)", body):
        if target.startswith(site):
            assert target[len(site) :].lstrip("#") in routes, (page, target)
        elif not target.startswith(("https://", "http://", "#")):
            assert (page.parent / target.split("#")[0]).exists(), (page, target)
        else:
            continue
        checked.add(target)
    if page.name == "LESSONS.md":
        for table in re.findall(r"(?:^\| .*\|$\n)+", body, flags=re.M):
            assert len(set(r.count("|") for r in table.splitlines())) == 1, table[:100]
        for slug in ids:
            for part in ["", "/figure", "/experiment", "/debug", "/workshop", "/apply"]:
                assert f"#lesson/{slug}{part})" in body, (slug, part)
    if page.name == "CLASSICS.md":
        for m in course:
            if "guide" in m:
                for lab in m["lessons"]:
                    assert f"#lesson/{lab['id']})" in body and lab["ref"] in body
print(f"{len(checked)} distinct course and repository links checked")
