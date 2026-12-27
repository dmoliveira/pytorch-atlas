"""Publish the eight semester investigations from their Markdown sources."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from lesson_text import disclosure

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "projects"
SITE = "https://dmoliveira.github.io/pytorch-atlas/"
# Order determines the suggested semester. IDs remain stable for links and backups.
PROJECTS = {
    "calibration": "regression autograd plots",
    "pipeline": "tables splits batches streams",
    "vision": "kernels digits segment transfer",
    "forecast": "spectrum forecast recurrent anomalies",
    "reading": "factors cosine faiss_search ranking",
    "language": "tokens attention encoder tiny_bert bigrams tiny_gpt",
    "scaling": "timing precision sampler parallel metrics",
    "deployment": "trees coreml sweep plots uncertainty serving int8",
}
MULTIPROCESS = {"pipeline", "scaling"}


def section(part):
    title, text = part.strip().split("\n\n", 1)
    return {"title": title, "text": text}


def read_project(slug):
    path = SOURCES / f"{slug}.md"
    prose, code = path.read_text().strip().split("\n\n```python\n")
    source, rest = code.split("\n```\n\n")
    lead, design, lab, analysis, question, *steps = re.split(
        r"^## ", prose + "\n\n" + rest, flags=re.M
    )
    title, intro = lead.split("\n\n", 1)
    assert title.startswith("# ") and len(steps) == 6, slug
    lab, metric, columns = lab.strip().rsplit("\n\n", 2)
    assert columns.startswith("| ") and columns.endswith(" |"), slug
    labels = [item.strip() for item in columns[1:-1].split("|")]
    assert len(labels) == len(set(labels)) == 4, slug

    check = section(question)
    prompt, hint, solution = check.pop("text").split("\n\n")
    answer = re.match(r"^\*\*(-?\d+(?:\.\d+)?)\*\* ", solution)
    assert hint.startswith("> ") and answer, slug
    check.update(prompt=prompt, hint=hint[2:], solution=solution, answer=answer[1])
    phases = [section(step) for step in steps]
    assert all(len(step["text"].split()) >= 40 for step in phases), slug
    assert len({step["title"] for step in phases}) == 6, slug
    program = f'''"""{title[2:]}

Run with Python and the course requirements. Use --reveal after your prediction.
{SITE}#project/{slug}
"""

{source}


if __name__ == "__main__":
    import sys

    if "--json" in sys.argv:
        import json
        from contextlib import redirect_stdout

        with redirect_stdout(sys.stderr):
            rows, answer = study()
        print(json.dumps([rows, answer], allow_nan=False))
    else:
        rows, answer = study()
        print({json.dumps(metric, ensure_ascii=False)})
        print({json.dumps(" | ".join(labels), ensure_ascii=False)})
        for row in rows:
            print(row[0], *(round(x, 4) for x in row[1:]), sep=" | ")
        if "--reveal" in sys.argv:
            print("Check", answer)
'''
    compile(program, str(path), "exec")
    data = dict(
        id=slug,
        title=title[2:],
        intro=intro.strip(),
        lessons=PROJECTS[slug].split(),
        design=section(design),
        lab=section(lab),
        metric=metric,
        labels=labels,
        analysis=section(analysis),
        check=check,
        steps=phases,
    )
    return data, program


def project_cells(project, program, cell, titles):
    slug = project["id"]
    link = f"{SITE}#project/{slug}"
    prereqs = " · ".join(
        f"[{titles[name]}]({SITE}#lesson/{name})" for name in project["lessons"]
    )
    design, lab, analysis, check = (
        project[k] for k in ("design", "lab", "analysis", "check")
    )
    cells = [
        cell(
            "markdown",
            f"# {project['title']}\n\n{project['intro']}\n\n[Interactive project]({link}) · [Setup](https://github.com/dmoliveira/pytorch-atlas#readme)\n\n{prereqs}",
        ),
        cell("markdown", f"## {design['title']}\n\n{design['text']}"),
        cell(
            "markdown", f"## {lab['title']}\n\n{lab['text']}\n\n**{project['metric']}**"
        ),
    ]
    if slug in MULTIPROCESS:
        name = f"atlas_{slug}.py"
        cells.extend(
            [
                cell("code", f"%%writefile {name}\n{program}"),
                cell(
                    "code",
                    f"""import subprocess, sys
output = subprocess.check_output([sys.executable, "{name}", "--reveal"], text=True)
*lines, result = output.splitlines()
assert result.startswith("Check ")
print(*lines, sep="\\n")""",
                ),
            ]
        )
        reveal = "print(result)"
    else:
        cells.append(cell("code", program))
        reveal = 'print("Check", answer)'
    cells.extend(
        [
            cell("markdown", f"## {analysis['title']}\n\n{analysis['text']}"),
            cell(
                "markdown",
                f"## {check['title']}\n\n{check['prompt']}\n\n"
                + disclosure("Hint", check["hint"]),
            ),
            cell(
                "code",
                "# Record your prediction and reasoning before running the next cell.",
            ),
            cell("code", reveal),
            cell("markdown", disclosure("Worked solution", check["solution"])),
        ]
    )
    for i, step in enumerate(project["steps"], 1):
        cells.append(
            cell(
                "markdown",
                f"## Weeks {2 * i - 1}–{2 * i} · {step['title']}\n\n{step['text']}",
            )
        )
        cells.append(
            cell("code", "# Record your evidence or add your experiment here.")
        )
    return cells


def publish_projects(course, cell, emit, notebook):
    titles = {lab["id"]: lab["title"] for m in course for lab in m["lessons"]}
    results = json.loads((SOURCES / "results.json").read_text())
    assert results.keys() == PROJECTS.keys()
    projects = []
    for slug in PROJECTS:
        project, program = read_project(slug)
        assert set(project["lessons"]) <= titles.keys(), slug
        project["rows"] = results[slug]
        projects.append(project)
        base = ROOT / "docs" / "projects" / slug
        emit(base.with_suffix(".py"), program)
        notebook(
            base.with_suffix(".ipynb"), project_cells(project, program, cell, titles)
        )
    data = json.dumps(projects, ensure_ascii=False, indent=2)
    emit(
        ROOT / "docs" / "projects.js",
        f"// Generated by scripts/build.py from projects/.\nexport const projects = {data};\n",
    )


def measure(slug, program):
    # Run fresh interpreters so the loader and DDP examples can spawn workers.
    with TemporaryDirectory() as folder:
        script = Path(folder) / f"atlas_{slug}.py"
        script.write_text(program)
        output = subprocess.check_output(
            [sys.executable, str(script), "--json"], text=True
        )
    return json.loads(output)


def compare(slug, observed, reference):
    if slug != "language":
        assert observed == reference, (slug, observed, reference)
        return
    # Small differences in floating-point reductions accumulate over 180 updates.
    # Only the trained decoder can vary. The count model and rule are fixed.
    assert len(observed) == len(reference), slug
    for row, saved in zip(observed, reference):
        assert row[:2] == saved[:2] and row[3] == saved[3], (slug, row, saved)
        assert math.isclose(row[2], saved[2], abs_tol=0.0003), (slug, row, saved)
        if row[2] != saved[2]:
            print(row[0], "decoder nats per token", row[2], "reference", saved[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", help="Project IDs in projects/")
    parser.add_argument("--record", help="Write measurements to a new file for review")
    args = parser.parse_args()
    if set(args.ids) - PROJECTS.keys():
        parser.error(f"Choose from {', '.join(PROJECTS)}")
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    reference = (
        {} if args.record else json.loads((SOURCES / "results.json").read_text())
    )
    results = {}
    for slug in args.ids or PROJECTS:
        project, program = read_project(slug)
        rows, answer = measure(slug, program)
        assert len(rows) >= 3 and len({r[0] for r in rows}) == len(rows), slug
        assert all(len(r) == len(project["labels"]) for r in rows), slug
        assert all(
            type(x) in (int, float) and math.isfinite(x) for r in rows for x in r[1:]
        ), slug
        results[slug] = [[row[0], *(round(v, 4) for v in row[1:])] for row in rows]
        key = project["check"]["answer"]
        places = len(key.partition(".")[2])
        assert math.isclose(answer, float(key), rel_tol=0, abs_tol=0.5 * 10**-places), (
            slug,
            answer,
            key,
        )
        if not args.record:
            compare(slug, results[slug], reference[slug])
        print(slug, len(rows), "settings. Answer", key, "verified.", flush=True)
    if args.record:
        with open(args.record, "x") as file:
            json.dump(results, file, ensure_ascii=False, indent=2)
            file.write("\n")


if __name__ == "__main__":
    main()
