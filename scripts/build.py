"""Publish the lab docstrings and Python examples as web content and notebooks."""

import ast
import json
import sys
from pathlib import Path

from classics import TRACKS
from exercises import challenge, exercise_index
from figures import build_figures
from lesson_text import after_lab, before_lab, practice, read_chapter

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
        "https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html",
    ),
    (
        "Gradients & optimization",
        "Trace derivatives and steer a training loop.",
        "autograd descent accumulate stability",
        "descent",
        "https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html",
    ),
    (
        "Data pipelines",
        "Read tables, batch samples and stream records.",
        "tables splits batches streams",
        "shards",
        "https://docs.pytorch.org/docs/stable/data.html",
    ),
    (
        "Neural networks",
        "Fit, evaluate and restore your first models.",
        "regression nonlinear modes checkpoints",
        "fit",
        "https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html",
    ),
    (
        "Prediction & decision trees",
        "Compare statistical, neural and tree baselines.",
        "baseline trees threshold anomalies",
        "threshold",
        "https://scikit-learn.org/stable/model_selection.html",
    ),
    (
        "Computer vision",
        "Detect edges, classify digits and score masks.",
        "kernels digits segment transfer",
        "kernels",
        "https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html",
    ),
    (
        "Signals & sequences",
        "Analyze frequencies, forecast and remove noise.",
        "spectrum forecast recurrent denoise",
        "signals",
        "https://docs.scipy.org/doc/scipy/tutorial/fft.html",
    ),
    (
        "Recommender systems",
        "Learn embeddings, retrieve candidates and rank.",
        "factors cosine faiss_search ranking",
        "cosine",
        "https://github.com/facebookresearch/faiss/wiki/Getting-started",
    ),
    (
        "Transformers",
        "Build attention, mask tokens and train a BERT head.",
        "tokens attention encoder tiny_bert",
        "attention",
        "https://huggingface.co/docs/transformers/model_doc/bert",
    ),
    (
        "GPUs & neural engines",
        "Profile devices, precision and Core ML inference.",
        "devices timing precision coreml",
        "memory",
        "https://docs.pytorch.org/docs/stable/notes/cuda.html",
    ),
    (
        "Distributed learning",
        "Partition data and synchronize training replicas.",
        "sampler shards parallel metrics",
        "shards",
        "https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html",
    ),
    (
        "Experiments & deployment",
        "Visualize runs, quantify uncertainty and test inputs.",
        "sweep plots uncertainty serving",
        "fit",
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html",
    ),
]
SOURCES = {
    "tables": "https://pandas.pydata.org/docs/user_guide/io.html",
    "trees": "https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html",
    "attention": "https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html",
    "devices": "https://docs.pytorch.org/docs/stable/notes/mps.html",
    "precision": "https://docs.pytorch.org/docs/stable/amp.html",
    "coreml": "https://apple.github.io/coremltools/docs-guides/source/convert-pytorch-workflow.html",
    "parallel": "https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html",
    "plots": "https://matplotlib.org/stable/users/explain/quick_start.html",
    "serving": "https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html",
    "sweep": "https://docs.pytorch.org/docs/stable/notes/randomness.html",
    "recurrent": "https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html",
    "ranking": "https://scikit-learn.org/stable/modules/model_evaluation.html",
}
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
    for i, (title, intro, ids, demo, url) in enumerate(MODULES):
        level = ["Foundations", "Applied", "Advanced"][i // 4]
        yield title, intro, ids, demo, url, level, {}
    for name, summary, art, prerequisite, modules in TRACKS:
        for title, intro, ids, demo in modules:
            guide = dict(summary=summary, art=art, prerequisite=prerequisite)
            yield title, intro, ids, demo, None, name, {"guide": guide}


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
    for i, (title, intro, ids, demo, url, level, extra) in enumerate(catalog()):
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
            ref = SOURCES.get(slug, url)
            reading = "Further reading"
            context = {}
            if extra:
                reading, ref = parts.pop().split("|")
                context["credit"] = reading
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
                (30 if extra else (15, 25, 35)[i // 4])
                + 15  # Worked calculation, second program and case study
                + (5 if len(code) > 600 else 0)
                + (10 if extra and len(code) > 1400 else 0)
            )
            chapter = read_chapter(i + 1, slug)
            chapters.add(ROOT / "chapters" / f"{i + 1:02}" / f"{slug}.md")
            context["chapter"] = chapter
            if slug in figures:
                context["figure"] = figures[slug]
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
            if slug in figures:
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
                    "On other systems, skip it and run the independent CPU experiment below. "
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
                cells.append(cell("code", code))
            cells.append(
                cell(
                    "markdown",
                    f"<details><summary>Compare your prediction</summary>\n\n{explanation}\n</details>",
                )
            )
            cells.extend(after_lab(chapter, cell))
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
    files = {lab["file"] for m in course for lab in m["lessons"]}
    assert len(files) == len(used) and files == {
        p.name for p in (DOCS / "labs").glob("*.py")
    }
    assert not figures.keys() - used, figures.keys() - used
    stray = set((ROOT / "chapters").glob("*/*.md")) - chapters
    assert not stray, f"Chapters outside the course: {sorted(stray)}"
    emit(DOCS / "course.json", json.dumps(course, ensure_ascii=False, indent=2) + "\n")
    emit(ROOT / "CLASSICS.md", reading_guide(course))
    emit(ROOT / "EXERCISES.md", exercise_index(course))
    print(f"{len(course)} modules, {len(used)} validated Python lessons")


if __name__ == "__main__":
    build()
