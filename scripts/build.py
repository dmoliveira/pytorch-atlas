"""Publish the lab docstrings and Python examples as web content and notebooks."""

import ast
import json
import sys
from pathlib import Path

from classics import TRACKS
from exercises import challenge, exercise_index
from figures import build_figures
from lesson_text import after_lab, before_lab, practice, read_chapter
from repair_cases import read_repairs, repair_cells

from applications import DIRECTORY as APPLICATIONS
from applications import application_cells, read_applications
from workshops import DIRECTORY, read_module, workshop_cells

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
# Preserve lesson URLs and saved progress when a Python module name has
# to change. In particular Transformers imports an optional "kernels" package.
FILENAMES = {"kernels": "edge_filter.py"}
MODULES = [
    (
        "Tensor fundamentals",
        "Index, reshape and combine multidimensional data.",
        "shapes strides broadcast matmul",
        "tensors",
    ),
    (
        "Gradients & optimization",
        "Trace derivatives and steer a training loop.",
        "autograd descent accumulate stability",
        "descent",
    ),
    (
        "Data pipelines",
        "Read tables, batch samples and stream records.",
        "tables splits batches streams",
        "shards",
    ),
    (
        "Neural networks",
        "Fit, evaluate and restore your first models.",
        "regression nonlinear modes checkpoints",
        "fit",
    ),
    (
        "Prediction & decision trees",
        "Compare statistical, neural and tree baselines.",
        "baseline trees threshold anomalies",
        "threshold",
    ),
    (
        "Computer vision",
        "Detect edges, classify digits and score masks.",
        "kernels digits segment transfer",
        "kernels",
    ),
    (
        "Signals & sequences",
        "Analyze frequencies, forecast and remove noise.",
        "spectrum forecast recurrent denoise",
        "signals",
    ),
    (
        "Recommender systems",
        "Learn embeddings, retrieve candidates and rank.",
        "factors cosine faiss_search ranking",
        "cosine",
    ),
    (
        "Transformers",
        "Build attention, mask tokens and train a BERT head.",
        "tokens attention encoder tiny_bert",
        "attention",
    ),
    (
        "GPUs & neural engines",
        "Profile devices, precision and Core ML inference.",
        "devices timing precision coreml",
        "memory",
    ),
    (
        "Distributed learning",
        "Partition data and synchronize training replicas.",
        "sampler shards parallel metrics",
        "shards",
    ),
    (
        "Experiments & deployment",
        "Visualize runs, quantify uncertainty and test inputs.",
        "sweep plots uncertainty serving",
        "fit",
    ),
]
EXTENDED = {
    "trees": "xgboost",
    "tiny_bert": "transformers>=4.48,<5",
    "faiss_search": "faiss-cpu",
}


def emit(path, content):
    if "--check" in sys.argv:
        assert path.read_text() == content, (
            f"Rebuild {path.name} with python scripts/build.py"
        )
    else:
        path.parent.mkdir(exist_ok=True)
        path.write_text(content)


def cell(kind, text):
    extra = dict(execution_count=None, outputs=[]) if kind == "code" else {}
    return dict(
        cell_type=kind, metadata={}, source=text.splitlines(keepends=True), **extra
    )


def catalog():
    for i, (title, intro, ids, demo) in enumerate(MODULES):
        level = ["Foundations", "Applied", "Advanced"][i // 4]
        yield title, intro, ids, demo, level, {}
    for name, summary, art, prerequisite, modules in TRACKS:
        for title, intro, ids, demo in modules:
            guide = dict(summary=summary, art=art, prerequisite=prerequisite)
            yield title, intro, ids, demo, name, {"guide": guide}


def lesson_guide(course):
    """Give the repository and classroom handouts stable links into each lesson."""
    site = "https://dmoliveira.github.io/pytorch-atlas/"
    levels = list(dict.fromkeys(m["level"] for m in course))
    lines = [
        "# PyTorch Atlas · Lesson library",
        "",
        "Follow a lesson in order, or choose a figure, a Python experiment, a debugging exercise, a workshop or a two-part problem. "
        "Each notebook contains all four lessons in its module. Notes link to the source text, including the worked solutions.",
        "",
        " · ".join(
            f"[{level}](#{level.lower().replace(' ', '-')})" for level in levels
        ),
        "",
        f"[Filter the lesson library]({site}#library) · [Browse workshops]({site}#library/workshop) · [Application problems]({site}#library/apply) · [Python setup](README.md#-run-your-first-lab) · [Original readings](CLASSICS.md) · [Coding exercises](EXERCISES.md) · [Project briefs](PROJECTS.md)",
    ]
    previous = None
    for i, module in enumerate(course, 1):
        if previous != module["level"]:
            previous = module["level"]
            lines.extend(["", f"## {previous}"])
        lines.extend(
            [
                "",
                f"### {i:02} · {module['title']}",
                "",
                f"[Notebook {i:02}](docs/notebooks/{i:02}.ipynb) · [Coding exercise]({site}#exercise/{i:02}) · [Module review]({site}#practice/{i:02})",
            ]
        )
        has_cases = "application" in module["lessons"][0]
        cases = (
            f" · [Application problems](applications/{i:02}.md)" if has_cases else ""
        )
        lines.extend(
            [
                "",
                f"[{module['project']}](workshops/{i:02}.md) · [Start the workshop]({site}#lesson/{module['lessons'][0]['id']}/workshop){cases}",
                "",
                "| Lesson | Interactive figure | Python experiment | Fix a bug | Workshop |"
                + (" Apply |" if has_cases else ""),
                "| --- | --- | --- | --- | --- |" + (" --- |" if has_cases else ""),
            ]
        )
        for lab in module["lessons"]:
            slug = lab["id"]
            path = f"{site}#lesson/{slug}"
            lines.append(
                f"| [{lab['title']}]({path})<br>[Notes](chapters/{i:02}/{slug}.md) · [Lab](docs/labs/{lab['file']}) "
                f"| [{lab['figure']['title']}]({path}/figure) "
                f"| [{lab['chapter']['experiment']['title']}]({path}/experiment) "
                f"| [{lab['repair']['title']}]({path}/debug) "
                f"| [{lab['workshop']['title']}]({path}/workshop) |"
                + (
                    f" [{lab['application']['title']}]({path}/apply) |"
                    if has_cases
                    else ""
                )
            )
    return "\n".join(lines) + "\n"


def reading_guide(course):
    """Keep the source index and direct teaching links in sync with the labs."""
    site = "https://dmoliveira.github.io/pytorch-atlas/"
    lines = [
        "# Classic experiments · Reading guide",
        "",
        "Start with a question. Before looking at the code, sketch the predicted result and name a condition that could change it. Follow a lab link for the executable version and its worked explanation. Then compare the small model with the original work.",
        "",
        "Each entry pairs an independently written experiment with a primary paper, an educator’s project or technical documentation. Cite the original work in your reports. Match its assumptions and evaluation protocol before comparing scores.",
        "",
        "[Open the course]("
        + site
        + ") · [Four-year project plan](PROJECTS.md) · [Download and run the labs](README.md#-run-your-first-lab)",
    ]
    for title, summary, art, prerequisite, _ in TRACKS:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                f'[<img alt="{title} study path" src="docs/assets/editions/{art}.webp" width="480">]({site}#classics/{art})',
                "",
                summary,
                "",
                f"[Review the prerequisite]({site}#lesson/{prerequisite}) · [Open this path]({site}#classics/{art})",
            ]
        )
        for i, m in enumerate(course, 1):
            if m["level"] != title:
                continue
            lines.extend(
                [
                    "",
                    f"### {i:02} · {m['title']}",
                    "",
                    m["intro"],
                    "",
                    f"[Explore the diagram]({site}#play/{m['demo']}) · [Open notebook](docs/notebooks/{i:02}.ipynb)",
                    "",
                    "| Lab | Before you run | Original reading |",
                    "| --- | --- | --- |",
                ]
            )
            for lesson in m["lessons"]:
                lines.append(
                    f"| [{lesson['title']}]({site}#lesson/{lesson['id']}) · [Python](docs/labs/{lesson['file']}) | {lesson['predict']} | [{lesson['credit']}]({lesson['ref']}) |"
                )
    return "\n".join(lines) + "\n"


def build():
    course = []
    used = set()
    chapters = set()
    figures = build_figures()
    measurements = json.loads((DIRECTORY / "results.json").read_text())
    for i, (title, intro, ids, demo, level, extra) in enumerate(catalog()):
        classic = "guide" in extra
        applications = {}
        if (APPLICATIONS / f"{i + 1:02}.md").exists():
            applications = read_applications(i + 1)
            assert list(applications) == ids.split()
        project, workshops = read_module(i + 1)
        assert list(workshops) == ids.split()
        extra["project"] = project
        repairs = read_repairs(i + 1)
        assert list(repairs) == ids.split()
        lessons = []
        cells = [
            cell(
                "markdown",
                f"# {title}\n\n{intro} Run cells in order. Each experiment can also run as a standalone Python file. Run the baseline first. If you change an assumption, predict which assertions should fail and update the checks to test your new prediction.\n\n[Installation and course guide](https://github.com/dmoliveira/pytorch-atlas#readme)",
            )
        ]
        for slug in ids.split():
            assert slug not in used
            used.add(slug)
            filename = FILENAMES.get(slug, slug + ".py")
            source = (DOCS / "labs" / filename).read_text()
            module = ast.parse(source)
            parts = ast.get_docstring(module).split("\n\n")
            reading, ref = parts.pop().split("|")
            context = {"credit": reading}
            prediction = parts.pop(3)
            explanation = parts.pop(3)
            context.update(predict=prediction, resolution=explanation)
            anticipate = f"\n\n**Before you run** — {prediction}"
            heading, lead, detail, exercise, answer, check, why = parts
            question, correct, other, last = check.split("|")
            code = "\n".join(source.splitlines()[module.body[0].end_lineno :]).strip()
            compile(code, slug, "exec")
            req = "coremltools==9.0" if slug == "coreml" else EXTENDED.get(slug)
            minutes = (
                (30 if classic else (15, 25, 35)[i // 4])
                + 20  # Worked calculation, second program, debugging and case study
                + (5 if len(code) > 600 else 0)
                + (10 if classic and len(code) > 1400 else 0)
            )
            chapter = read_chapter(i + 1, slug)
            chapters.add(ROOT / "chapters" / f"{i + 1:02}" / f"{slug}.md")
            context["chapter"] = chapter
            context["figure"] = figures[slug]
            context["repair"] = repairs[slug]
            workshop = workshops[slug]
            workshop.update(measurements.pop(slug))
            context["workshop"] = workshop
            minutes += 25
            if slug in applications:
                context["application"] = applications[slug]
                minutes += 15
            lessons.append(
                dict(
                    id=slug,
                    file=filename,
                    title=heading,
                    lead=lead,
                    detail=detail,
                    exercise=exercise,
                    answer=answer,
                    question=question,
                    choices=[correct, other, last],
                    why=why,
                    code=code,
                    ref=ref,
                    minutes=minutes,
                    req=req,
                    **context,
                )
            )
            cells.append(
                cell(
                    "markdown",
                    f"## {heading}\n\n{lead}\n\n{detail}\n\n[{reading}]({ref})",
                )
            )
            cells.extend(before_lab(chapter, cell))
            model = figures[slug]
            cells.append(
                cell(
                    "markdown",
                    f"**[Interactive figure · {model['title']}](https://dmoliveira.github.io/pytorch-atlas/#lesson/{slug}/figure)**\n\n{model['prompt']}",
                )
            )
            cells.append(cell("markdown", f"### Python lab{anticipate}"))
            if req:
                info = (
                    "The conversion cell requires an Apple silicon Mac. "
                    "On other systems, skip it and run the independent CPU experiment and workshop below. "
                    if slug == "coreml"
                    else ""
                )
                cells.append(
                    cell(
                        "markdown",
                        f"{info}Extra package for this example, install with `%pip install '{req}'`",
                    )
                )
            if slug == "faiss_search":
                cells.append(
                    cell(
                        "markdown",
                        "The PyTorch and FAISS wheels can bundle different OpenMP runtimes on macOS. Run this search in a fresh interpreter to isolate them. Edit the code below and rerun both cells to repeat the experiment.",
                    )
                )
            if slug in {"streams", "parallel", "faiss_search"}:
                cells.append(cell("code", f"%%writefile atlas_{slug}.py\n{code}"))
                cells.append(
                    cell(
                        "code",
                        f"import subprocess, sys\nresult = subprocess.run([sys.executable, 'atlas_{slug}.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\nprint(result.stdout)\nresult.check_returncode()",
                    )
                )
            else:
                primary = cell("code", code)
                if slug == "coreml":
                    primary["metadata"]["tags"] = ["requires-apple-silicon"]
                cells.append(primary)
            cells.append(
                cell(
                    "markdown",
                    f"<details><summary>Compare your prediction</summary>\n\n{explanation}\n</details>",
                )
            )
            cells.extend(after_lab(chapter, cell))
            cells.extend(repair_cells(repairs[slug], cell))
            cells.extend(workshop_cells(slug, workshop, cell))
            if slug in applications:
                cells.extend(application_cells(applications[slug], cell))
            cells.extend(
                [
                    cell(
                        "markdown",
                        f"### Try it yourself\n\n{exercise}\n\n**Check** — {question}",
                    ),
                    cell(
                        "code",
                        "# Record your hypothesis, change one variable and compare.",
                    ),
                    cell(
                        "markdown",
                        f"<details><summary>Worked answer</summary>\n\n{answer}\n\n{correct}. {why}\n</details>",
                    ),
                ]
            )
            cells.extend(practice(chapter, cell))
        problem, final_cells = challenge(ROOT, i + 1, cell, emit)
        cells.extend(final_cells)
        course.append(
            dict(
                title=title,
                challenge=problem,
                intro=intro,
                level=level,
                lessons=lessons,
                demo=demo,
                **extra,
            )
        )
        nb = dict(
            nbformat=4,
            nbformat_minor=2,
            metadata=dict(
                kernelspec=dict(
                    display_name="Python 3", language="python", name="python3"
                )
            ),
            cells=cells,
        )
        emit(
            DOCS / "notebooks" / f"{i + 1:02}.ipynb",
            json.dumps(nb, ensure_ascii=False, indent=1) + "\n",
        )
    assert not measurements, f"Unused measurements {sorted(measurements)}"
    files = {lab["file"] for m in course for lab in m["lessons"]}
    assert len(files) == len(used) and files == {
        p.name for p in (DOCS / "labs").glob("*.py")
    }
    assert {p.stem for p in (ROOT / "repairs").glob("*.md")} == {
        f"{i + 1:02}" for i in range(len(course))
    }
    assert figures.keys() == used, figures.keys() ^ used
    stray = set((ROOT / "chapters").glob("*/*.md")) - chapters
    assert not stray, f"Chapters outside the course: {sorted(stray)}"
    emit(DOCS / "course.json", json.dumps(course, ensure_ascii=False, indent=2) + "\n")
    emit(ROOT / "LESSONS.md", lesson_guide(course))
    emit(ROOT / "CLASSICS.md", reading_guide(course))
    emit(ROOT / "EXERCISES.md", exercise_index(course))
    print(f"{len(course)} modules, {len(used)} validated Python lessons")


if __name__ == "__main__":
    build()
