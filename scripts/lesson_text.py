"""Parse the small, shared Markdown format used by lessons and notebooks."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = ("idea", "worked", "walkthrough", "experiment", "challenge")


def read_chapter(module, slug):
    path = ROOT / "chapters" / f"{module:02}" / f"{slug}.md"
    text = path.read_text().strip()
    # Pull the fenced example out first. Its Python comments can resemble headings.
    intro, fenced = text.split("\n\n```python\n")
    code, ending = fenced.split("\n```\n\n")
    text = intro + "\n\n```\n\n" + ending
    pieces = re.split(r"^#{1,2} (.+)$", text, flags=re.MULTILINE)
    assert len(pieces) == 1 + 2 * len(SECTIONS) and not pieces[0], path
    chapter = {}
    for name, title, body in zip(SECTIONS, pieces[1::2], pieces[2::2]):
        chapter[name] = dict(title=title, text=body.strip())

    worked = chapter["worked"]
    worked["text"], check = worked["text"].split("\n\n### Quick check\n\n")
    question, hint, reason = check.split("\n\n")
    result = re.fullmatch(r"\*\*(-?\d+(?:\.\d+)?)\*\*(.+)", reason)
    assert result and hint.startswith("> "), path
    worked.update(question=question, hint=hint[2:], answer=result[1], reason=result[2])
    tables = [block for block in worked["text"].split("\n\n") if block.startswith("|")]
    assert len(tables) == 1, path
    rows = tables[0].splitlines()
    assert len(rows) >= 4 and re.fullmatch(r"(\| --- ){2,}\|", rows[1]), path
    assert all(
        row.startswith("| ")
        and row.endswith(" |")
        and row.count("|") == rows[0].count("|")
        for row in rows
    ), path

    experiment = chapter["experiment"]
    experiment["text"], experiment["after"] = experiment["text"].split("\n\n```\n\n")
    tree = ast.parse(code, filename=str(path))
    assert any(
        isinstance(node, ast.Assert)
        or (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr.startswith("assert_")
        )
        for node in ast.walk(tree)
    ), path
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
        for node in ast.walk(tree)
    ), path
    experiment["code"] = code
    dependencies = {
        "torch": "PyTorch",
        "sklearn": "scikit-learn",
        "numpy": "NumPy",
        "pandas": "pandas",
        "scipy": "SciPy",
    }
    imports = {
        name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for name in (
            [node.module]
            if isinstance(node, ast.ImportFrom)
            else [item.name for item in node.names]
        )
    }
    packages = [label for name, label in dependencies.items() if name in imports]
    experiment["packages"] = ", ".join(packages) or "Standard library"

    task = chapter["challenge"]
    task["text"], rest = task["text"].split("\n\n> ")
    task["hint"], task["solution"] = rest.split("\n\n### Worked solution\n\n")
    for section in chapter.values():
        for key, value in section.items():
            if key == "code":
                continue
            assert value.strip() and value == value.strip("\n"), (path, key)
            assert all(p.count("`") % 2 == 0 for p in value.splitlines()), path
            assert "###" not in value and "``" not in value, path
    return chapter


def heading(section):
    return f"### {section['title']}\n\n{section['text']}"


def disclosure(label, text):
    return f"<details><summary>{label}</summary>\n\n{text}\n\n</details>"


def before_lab(chapter, cell):
    worked = chapter["worked"]
    return [
        cell("markdown", heading(chapter["idea"])),
        cell("markdown", heading(worked)),
        cell(
            "markdown",
            f"#### Quick check\n\n{worked['question']}\n\n"
            + disclosure("Hint", worked["hint"])
            + "\n\n"
            + disclosure(
                "Check your reasoning", f"**{worked['answer']}**{worked['reason']}"
            ),
        ),
    ]


def after_lab(chapter, cell):
    experiment = chapter["experiment"]
    return [
        cell("markdown", heading(chapter["walkthrough"])),
        cell(
            "markdown",
            heading(experiment)
            + f"\n\n*Independent CPU experiment · {experiment['packages']}*",
        ),
        cell("code", experiment["code"]),
        cell("markdown", experiment["after"]),
    ]


def practice(chapter, cell):
    task = chapter["challenge"]
    return [
        cell("markdown", heading(task) + "\n\n" + disclosure("Hint", task["hint"])),
        cell(
            "code",
            "# Work through the new case here. Check your assumptions before opening the solution.",
        ),
        cell("markdown", disclosure("Worked solution", task["solution"])),
    ]
