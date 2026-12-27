// Index the published lesson text once when search first opens. Leave
// solutions, review answers and student-written text out of the index.
export function normalize(text) {
  return text
    .normalize("NFKD")
    .replace(/\p{M}/gu, "")
    .toLowerCase()
    .replace(/[\s_\-·]+/g, " ")
    .trim();
}

function index(lesson, module) {
  const { chapter, figure } = lesson;
  const fields = [
    lesson.id,
    lesson.title,
    lesson.credit,
    module.title,
    module.level,
    lesson.lead,
    lesson.detail,
  ].map(normalize);
  const parts = [
    ["idea", "Concept", chapter.idea],
    ["worked", "Worked example", chapter.worked],
    [
      "figure",
      "Interactive figure",
      {
        title: figure.title,
        text: [figure.control, figure.measure, figure.prompt].join(" "),
      },
    ],
    [
      "lab",
      "Python lab",
      { title: lesson.file, code: lesson.code, text: lesson.predict },
    ],
    ["walkthrough", "Code tour", chapter.walkthrough],
    ["experiment", "Experiment", chapter.experiment],
    [
      "debug",
      "Debugging exercise",
      {
        title: lesson.repair.title,
        text: lesson.repair.prompt,
        code: lesson.repair.code.split("\n").slice(0, -4).join("\n"),
      },
    ],
    [
      "workshop",
      "Workshop",
      {
        title: lesson.workshop.title,
        text: [
          module.project,
          lesson.workshop.text,
          ...["theory", "plan", "interpretation", "task"].map(
            (k) => lesson.workshop[k].text,
          ),
        ].join(" "),
        code: lesson.workshop.code,
      },
    ],
    [
      "apply",
      "Apply",
      {
        title: lesson.application.title,
        text: [
          lesson.application.text,
          ...lesson.application.steps.map((step) => step.question),
        ].join(" "),
      },
    ],
    ["challenge", "Practice", chapter.challenge],
    [
      "quiz",
      "Knowledge check",
      {
        title: lesson.question,
        text: lesson.review.setup + " " + lesson.review.variant.question,
      },
    ],
  ].map(([part, label, item]) => ({
    part,
    label,
    title: item.title,
    heading: normalize(item.title),
    body: normalize(
      [item.text, item.question, item.code, item.after]
        .filter(Boolean)
        .join(" "),
    ),
  }));
  return {
    lesson,
    fields,
    parts,
    exercises: normalize(lesson.exercise),
  };
}

function match(entry, terms) {
  const { lesson, fields, parts, exercises } = entry;
  if (!terms.length) return { lesson, score: 0 };
  const query = terms.join(" ");
  // Prefer names and the first lines of the lesson for general searches.
  // Deep-link to the matching section for more specific queries.
  const ranks = terms.map((q) =>
    fields.findIndex((value) => value.includes(q)),
  );
  const missing = terms.filter((_, i) => ranks[i] === -1);
  let score = ranks.reduce(
    (total, r) => total + (r === -1 ? 0 : fields.length - r),
    0,
  );
  if (fields[0] === query || fields[1] === query) score += 250;
  if (!missing.length && fields.some((field) => field.includes(query)))
    score += 30;
  let best,
    strength = 0;
  for (const part of parts) {
    const exact = part.heading === query;
    if (!missing.length && !exact) continue;
    const hits = terms.filter(
      (q) => part.heading.includes(q) || part.body.includes(q),
    );
    if (!hits.length || (!exact && !missing.some((q) => hits.includes(q))))
      continue;
    const count = hits.filter((q) => part.heading.includes(q)).length;
    const weight =
      hits.length +
      count * 3 +
      (exact
        ? 150
        : part.heading.includes(query)
          ? 25
          : part.body.includes(query)
            ? 8
            : 0);
    if (weight > strength) {
      strength = weight;
      best = part;
    }
  }
  if (
    !missing.every(
      (q) =>
        exercises.includes(q) ||
        parts.some((p) => p.body.includes(q) || p.heading.includes(q)),
    )
  )
    return null;
  return { lesson, score: score + strength, section: best };
}

export function lessonSearch(lessons, modules) {
  const entries = lessons.map((lesson) => index(lesson, modules[lesson.i]));
  return (terms) =>
    entries
      .map((entry) => match(entry, terms))
      .filter(Boolean)
      .sort((a, b) => b.score - a.score);
}
