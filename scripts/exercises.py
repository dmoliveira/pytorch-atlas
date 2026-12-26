"""Generate student files and notebook sections from the tested solutions."""

import ast

SITE = "https://dmoliveira.github.io/pytorch-atlas/"
PENDING = "    raise PendingExercise  # Replace this line with your implementation."


def challenge(root, n, cell, emit):
    """Extract functions from known course files without importing scientific libraries."""
    path = root / "solutions" / f"{n:02}.py"
    text = path.read_text()
    tree = ast.parse(text)
    title, prompt, hint, why = ast.get_docstring(tree).split("\n\n")
    solution, tests = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    assert tests.name == "check" and not solution.decorator_list
    imports = "".join(
        text.splitlines(keepends=True)[tree.body[0].end_lineno : solution.lineno - 1]
    ).strip()
    if imports:
        imports += "\n\n\n"
    answer = ast.get_source_segment(text, solution)
    signature = answer.splitlines()[0]
    assert signature.endswith(":"), f"Use a single-line signature in {path}"
    stub = f"{signature}\n{PENDING}"
    checks = ast.get_source_segment(text, tests)
    name = solution.name
    code = f"""{imports}class PendingExercise(Exception):
    pass


{stub}


{checks}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable the checks.")
    try:
        check({name})
    except PendingExercise:
        print("Pending. Implement {name} and run again.")
    else:
        print("Checks passed for {name}. Add one test of your own.")
"""
    header = f'"""Exercise {n:02} · {title}\n\n{prompt}\n\nHint — {hint}\n"""\n\n'
    if not imports:
        header += "\n"
    emit(root / "docs" / "exercises" / f"{n:02}.py", header + code)
    cells = [
        cell(
            "markdown",
            f"""## Coding exercise · {title}

{prompt}

Replace `raise PendingExercise` in `{name}`. Run the next cell on its own and read the first failing assertion. After the checks pass, add a new test that might break your implementation.

<details><summary>Hint</summary>

{hint}

</details>""",
        ),
        cell("code", code),
        cell(
            "markdown",
            f"""<details><summary>One implementation and why it works</summary>

```python
{answer}
```

{why}

</details>

[Return to the exercise]({SITE}#exercise/{n:02}) · [Review this module]({SITE}#practice/{n:02})""",
        ),
    ]
    return {
        "title": title,
        "prompt": prompt,
        "hint": hint,
        "why": why,
        "name": name,
        "stub": stub,
        "answer": answer,
    }, cells


def exercise_index(course):
    lines = [
        "# 28 coding exercises",
        "",
        f"[Open the exercise list]({SITE}#exercises) · [Install the Python libraries](README.md#-run-your-first-lab)",
        "",
        "Pick one problem and save a copy of its starter. Each file runs independently on a CPU. It contains the prompt, a hint, a function to complete and small tests you can read. The same problem appears at the end of its notebook. In Colab or Jupyter you can run that last code cell on its own.",
        "",
        "```bash",
        "python docs/exercises/13.py",
        "```",
        "",
        "The unedited program prints **Pending**. Replace the line containing `raise PendingExercise`. Run the program again to see the first failing assertion or **Checks passed**. Run with normal Python settings so assertions stay on. A passing result covers just the examples in the file. Add a case with different dimensions or a difficult input and explain what it protects against.",
        "",
        "| Module | Problem | Starter | Notebook | Reference |",
        "| --- | --- | --- | --- | --- |",
    ]
    for n, m in enumerate(course, 1):
        num = f"{n:02}"
        lines.append(
            f"| {num} · {m['title']} | [{m['challenge']['title']}]({SITE}#exercise/{num}) | [{num}.py](docs/exercises/{num}.py) | [Open](docs/notebooks/{num}.ipynb) | [Solution](solutions/{num}.py) |"
        )
    lines.extend(
        [
            "",
            "## Reviewing a classmate’s implementation",
            "",
            "1. Trace one example on paper, including intermediate shapes or index ranges.",
            "2. Suggest a realistic counterexample that the supplied checks might miss.",
            "3. Estimate time and memory as the batch, sequence or dataset grows.",
            "4. Compare approaches after both students can explain the answer. Keep the tests that exposed a mistake.",
            "",
        ]
    )
    return "\n".join(lines)
