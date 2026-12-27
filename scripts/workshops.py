"""Read the four investigations in one module without importing teaching libraries."""

import ast
import re
from pathlib import Path
from textwrap import indent

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "workshops"
ISOLATED = {"faiss_search", "parallel"}


def read_module(number):
    path = DIRECTORY / f"{number:02}.md"
    header, *entries = re.split(r"^## ", path.read_text().strip(), flags=re.M)
    assert header.startswith("# ") and len(entries) == 4, path
    title = header[2:].strip()
    workshops = {}
    for entry in entries:
        name, body = entry.strip().split("\n\n", 1)
        slug, heading = name.split(" · ", 1)
        assert slug not in workshops, slug
        # Split out Python first so its comments do not become headings.
        lesson, program = body.split("\n\n```python\n")
        code, tail = program.split("\n```\n\n")
        columns, review = tail.split("\n\n", 1)
        intro, theory, plan = re.split(r"^### ", lesson, flags=re.M)
        interpretation, exercise, solution = re.split(r"^### ", review, flags=re.M)[1:]
        assert solution.startswith("Worked solution\n\n"), slug
        task, hint = exercise.split("\n\n> ")
        steps = {}
        for key, part in zip(
            ("theory", "plan", "interpretation", "task"),
            (theory, plan, interpretation, task),
        ):
            subtitle, text = part.strip().split("\n\n", 1)
            steps[key] = dict(title=subtitle, text=text)

        assert columns.startswith("| ") and columns.endswith(" |"), slug
        labels = [label.strip() for label in columns[1:-1].split("|")]
        (target,) = [j for j, name in enumerate(labels) if name.startswith("**")]
        assert 2 < len(labels) <= 5 and target > 0, slug
        assert labels[target].endswith("**"), slug
        labels[target] = labels[target][2:-2]
        assert len(labels) == len(set(labels)) and all(labels), slug
        assert all(len(label) < 36 for label in labels), slug
        prose = [
            intro.strip(),
            hint.strip(),
            solution,
            *(s["text"] for s in steps.values()),
        ]
        assert all(
            p.strip() and all(line.count("`") % 2 == 0 for line in p.splitlines())
            for p in prose
        ), slug
        assert len(intro.split("\n\n")) >= 3, slug
        assert all(len(s["text"].split()) >= 25 for s in steps.values()), slug
        tree = ast.parse(code, filename=str(path))
        assert any(
            isinstance(node, ast.Assert)
            or (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr.startswith("assert_")
            )
            for node in ast.walk(tree)
        ), slug
        # A standalone file and notebook cell share the identical calculation.
        report = (
            f"print(*{labels!r}, sep=' | ')\n"
            "for row in rows:\n"
            "    print(*row, sep=' | ')\n"
            "if '--reveal' in sys.argv:\n"
            "    print('New case', *probe, sep=' | ')"
        )
        # Spawned workers import this file. Only the parent prints results.
        if slug == "parallel":
            report = indent(report, "    ")
        program = "import sys\n" + code + "\n\n" + report
        compile(program, slug, "exec")
        workshops[slug] = dict(
            title=heading,
            text=intro.strip(),
            code=program,
            labels=labels,
            target=target,
            hint=hint.strip(),
            solution=solution.split("\n\n", 1)[1].strip(),
            **steps,
        )
    return title, workshops


def workshop_cells(slug, workshop, cell):
    def section(key):
        part = workshop[key]
        return f"#### {part['title']}\n\n{part['text']}"

    program = [cell("code", workshop["code"])]
    reveal = "print('New case', *probe, sep=' | ')"
    if slug in ISOLATED:
        # Keep native libraries and spawned workers out of the notebook kernel.
        # Collect the answer in that same run and show it after the exercise.
        reveal = "print(new_case)"
        filename = f"atlas_{slug}_workshop.py"
        program = [
            cell("code", f"%%writefile {filename}\n" + workshop["code"]),
            cell(
                "code",
                f"""import subprocess, sys
result = subprocess.run([sys.executable, '{filename}', '--reveal'], capture_output=True, text=True)
result.check_returncode()
*lines, new_case = result.stdout.strip().splitlines()
assert new_case.startswith('New case | ')
print(*lines, sep='\\n')""",
            ),
        ]
    images = []
    if "views" in workshop:
        images = [
            cell(
                "code",
                """from matplotlib import pyplot as plt
limit = max(abs(value) for grid in views.values() for row in grid for value in row) or 1
signed = any(value < 0 for grid in views.values() for row in grid for value in row)
fig, axes = plt.subplots(1, len(views), figsize=(3 * len(views), 3), squeeze=False)
for axis, (name, grid) in zip(axes[0], views.items()):
    axis.imshow(grid, cmap="RdBu" if signed else "Greys",
                vmin=-limit if signed else 0, vmax=limit, interpolation="nearest")
    axis.set_title(name)
    axis.set_axis_off()
plt.tight_layout()
plt.show()
plt.close(fig)""",
            )
        ]
    return [
        cell(
            "markdown",
            f"### Workshop · {workshop['title']}\n\n{workshop['text']}\n\n"
            + section("theory")
            + "\n\n"
            + section("plan"),
        ),
        *program,
        *images,
        cell(
            "markdown",
            section("interpretation")
            + "\n\n"
            + section("task")
            + f"\n\n<details><summary>Hint</summary>\n\n{workshop['hint']}\n\n</details>",
        ),
        cell(
            "code",
            f"# Record your prediction for {workshop['labels'][workshop['target']]} before running this cell.\n"
            + reveal,
        ),
        cell(
            "markdown",
            "<details><summary>Worked solution</summary>\n\n"
            + workshop["solution"]
            + "\n\n</details>",
        ),
    ]
