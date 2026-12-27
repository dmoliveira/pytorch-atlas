"""Read the two knowledge checks and their option-specific hints."""

import re
from pathlib import Path

from lesson_text import disclosure

DIRECTORY = Path(__file__).resolve().parents[1] / "reviews"


def read_reviews(module):
    path = DIRECTORY / f"{module:02}.md"
    header, *entries = re.split(r"^## ", path.read_text().strip(), flags=re.M)
    assert header.startswith("# ") and len(entries) == 4, path
    reviews = {}
    for entry in entries:
        slug, body = entry.strip().split("\n\n", 1)
        first, second = body.split("\n\n### ")
        setup, *hints = first.split("\n\n> ")
        question, options, why, *more = second.split("\n\n")
        assert slug not in reviews and question.endswith("?"), slug
        choices = options.splitlines()
        assert len(choices) == len(set(choices)) == 3, slug
        assert all(s.startswith("- ") for s in choices), slug
        assert len(hints) == len(more) == 2, slug
        assert all(s.startswith("> ") for s in more), slug
        assert len(why.split()) >= 15 and len(set(hints + more)) == 4, slug
        assert all(line.count("`") % 2 == 0 for line in entry.splitlines()), slug
        reviews[slug] = dict(
            setup=setup,
            hints=hints,
            variant=dict(
                question=question,
                choices=[choice[2:] for choice in choices],
                why=why,
                hints=[hint[2:] for hint in more],
            ),
        )
    return reviews


def review_cells(lesson, index, cell):
    review = lesson["review"]
    cards = [
        ("Knowledge check", review["setup"], lesson, review["hints"]),
        ("Another case", "", review["variant"], review["variant"]["hints"]),
    ]
    cells = []
    for n, (title, setup, card, hints) in enumerate(cards):
        # Keep the correct position independent of the source file order.
        order = [(index + n + i + 1) % 3 for i in range(3)]
        letters = "ABC"
        options = "\n".join(
            f"- **{letters[i]}** {card['choices'][choice]}"
            for i, choice in enumerate(order)
        )
        clues = "\n\n".join(
            f"**{letters[order.index(i)]}** {hint}" for i, hint in enumerate(hints, 1)
        )
        explanation = (
            f"**{letters[order.index(0)]}** {card['choices'][0]}\n\n{card['why']}"
        )
        text = [
            f"### {title}",
            setup,
            card["question"],
            options,
            disclosure("Hints for the two alternatives", clues),
            disclosure("Answer and reasoning", explanation),
        ]
        cells.append(cell("markdown", "\n\n".join(t for t in text if t)))
    return cells
