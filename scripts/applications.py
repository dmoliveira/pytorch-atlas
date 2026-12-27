"""Read two-step application problems and verify their worked calculations."""

import argparse
import math
import re
from pathlib import Path

from lesson_text import disclosure

DIRECTORY = Path(__file__).resolve().parents[1] / "applications"


def read_applications(module):
    path = DIRECTORY / f"{module:02}.md"
    header, *problems = re.split(r"^## ", path.read_text().strip(), flags=re.M)
    assert header.startswith("# ") and len(problems) == 4, path
    applications = {}
    for problem in problems:
        title, body = problem.split("\n\n", 1)
        slug, heading = title.split(" · ", 1)
        assert slug not in applications, slug
        lesson, program = body.split("\n\n```python\n")
        code, end = program.split("\n```")
        assert not end.strip(), slug
        text, first, second, solution = re.split(r"^### ", lesson, flags=re.M)
        assert len(text.strip().split("\n\n")) >= 2, slug
        for block in text.split("\n\n"):
            if block.startswith("|"):
                rows = block.splitlines()
                assert len(rows) >= 4 and re.fullmatch(r"(\| --- ){2,}\|", rows[1]), (
                    slug
                )
                assert all(row.count("|") == rows[0].count("|") for row in rows), slug
        assert solution.startswith("Worked solution\n\n"), slug
        solution = solution.split("\n\n", 1)[1].strip()
        answers = re.findall(r"^\*\*(-?\d+(?:\.\d+)?)\*\* ", solution, flags=re.M)
        assert len(answers) == 2, slug
        steps = []
        for part, answer in zip([first, second], answers):
            label, prompt = part.strip().split("\n\n", 1)
            question, hint = prompt.split("\n\n> ")
            assert len(question.split()) >= 10 and len(hint.split()) >= 5, slug
            steps.append(dict(label=label, question=question, hint=hint, answer=answer))
        assert steps[0]["label"] != steps[1]["label"], slug
        assert all(line.count("`") % 2 == 0 for line in lesson.splitlines()), slug
        assert len(solution.split()) >= 45, slug
        program = (
            code
            + "\n\n"
            + f"print({steps[0]['label']!r}, first)\n"
            + f"print({steps[1]['label']!r}, second)"
        )
        compile(program, str(path), "exec")
        applications[slug] = dict(
            title=heading,
            text=text.strip(),
            steps=steps,
            solution=solution,
            code=program,
        )
    return applications


def application_cells(case, cell):
    prompts = [
        f"#### {step['label']}\n\n{step['question']}\n\n"
        + disclosure("Hint", step["hint"])
        for step in case["steps"]
    ]
    return [
        cell(
            "markdown",
            f"### Apply · {case['title']}\n\n{case['text']}\n\n" + "\n\n".join(prompts),
        ),
        cell(
            "code", "# Work out both quantities before running the calculation below."
        ),
        cell("markdown", disclosure("Worked solution", case["solution"])),
        cell("code", case["code"]),
    ]


def verify(slug, case):
    namespace = {"__name__": "__main__"}
    exec(compile(case["code"], slug, "exec"), namespace)
    for key, step in zip(["first", "second"], case["steps"]):
        answer = step["answer"]
        observed = namespace[key]
        places = len(answer.partition(".")[2])
        assert math.isfinite(observed) and math.isclose(
            observed,
            float(answer),
            rel_tol=0,
            abs_tol=0.5 * 10**-places if places else 1e-12,
        ), (slug, step["label"], observed, answer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", nargs="*", type=int, help="Verify specific modules")
    args = parser.parse_args()
    count = 0
    for number in args.modules or sorted(int(p.stem) for p in DIRECTORY.glob("*.md")):
        for slug, case in read_applications(number).items():
            verify(slug, case)
            count += 1
    print(f"Verified {2 * count} answers across {count} application problems")
