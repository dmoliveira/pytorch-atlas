"""Build one-line debugging exercises for the reader and notebooks."""

import ast
import re
from pathlib import Path

MARKER = "  # edit"
ROOT = Path(__file__).resolve().parents[1]


def read_repairs(number):
    path = ROOT / "repairs" / f"{number:02}.md"
    cases = {}
    for entry in re.split(r"^## ", path.read_text().strip(), flags=re.M)[1:]:
        heading, content = entry.strip().split("\n\n", 1)
        slug, title = heading.split(" · ", 1)
        assert slug not in cases, slug
        prompt, content = content.split("\n\n```python\n")
        code, content = content.split("\n```\n\n")
        lines = code.splitlines()
        (line,) = [i for i, s in enumerate(lines) if s.endswith(MARKER)]
        assert len(prompt) > 60 and lines[line][0] != " ", slug
        observed, *choices = content.split("\n\n### ")
        observed = re.fullmatch(r"Observed `([^`]+)`", observed)[1]
        options = []
        for choice in choices:
            patch, reason = choice.split("\n\n", 1)
            change, output = re.fullmatch(r"`([^`]+)` → `([^`]+)`", patch).groups()
            assert len(reason) > 75 and reason.count("`") % 2 == 0, slug
            options.append(dict(line=change, output=output, reason=reason))
        assert len(options) == 2, slug
        target = options[0]["output"]
        assert observed != target and options[1]["output"] != target, slug
        assert (
            len({lines[line].removesuffix(MARKER), *(o["line"] for o in options)}) == 3
        )
        for literal in [observed, *(o["output"] for o in options)]:
            ast.literal_eval(literal)
        code += (
            f"\nexpected = {target}\n"
            'print("Observed", result)\n'
            'print("Expected", expected)\n'
            'print("Pass" if result == expected else "Check the marked line")'
        )
        case = dict(
            title=title,
            prompt=prompt,
            code=code,
            line=line,
            observed=observed,
            options=options,
        )
        for variant, _, _ in programs(case):
            compile(variant, slug, "exec")
        cases[slug] = case
    assert len(cases) == 4, path
    return cases


def programs(case):
    """Yield the starter and both replacements with their expected traces."""
    yield case["code"], case["observed"], False
    for i, option in enumerate(case["options"]):
        lines = case["code"].splitlines()
        lines[case["line"]] = option["line"] + MARKER
        yield "\n".join(lines), option["output"], i == 0


def repair_cells(case, cell):
    good, near = case["options"]
    return [
        cell(
            "markdown",
            f"### Debug · {case['title']}\n\n{case['prompt']}\n\n"
            "The starter deliberately gives a wrong answer. Run it, replace the line marked `# edit` and rerun the cell. Keep the target fixed.",
        ),
        cell("code", case["code"]),
        cell(
            "markdown",
            "<details><summary>Compare two repairs</summary>\n\n"
            f"**Fix**\n\n```python\n{good['line']}\n```\n\n{good['reason']}\n\n"
            f"**Another attempt**\n\n```python\n{near['line']}\n```\n\n"
            f"This gives `{near['output']}`. {near['reason']}\n\n</details>",
        ),
    ]
