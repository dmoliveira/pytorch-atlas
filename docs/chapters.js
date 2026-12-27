// Markdown is limited to the constructs validated by scripts/lesson_text.py.
// Escape all prose and table cells before inserting the inline code spans.
const sections = {
  idea: "Concept",
  worked: "Example",
  figure: "Figure",
  lab: "Python",
  walkthrough: "Code tour",
  experiment: "Experiment",
  debug: "Debug",
  workshop: "Workshop",
  challenge: "Practice",
};

export const isLessonSection = (part) =>
  typeof part === "string" && Object.hasOwn(sections, part);

export function jumpToSection(part) {
  if (!isLessonSection(part)) return false;
  const target = document.getElementById("chapter-" + part);
  if (!target) return false;
  target.focus({ preventScroll: true });
  target.scrollIntoView({ block: "start" });
  markSection();
  return true;
}

// Track progress through the article without writing a history entry on scroll.
// Read the heading positions after layout so open hints and films count too.
function markSection() {
  const outline = document.querySelector(".lessonMap");
  if (!outline) return;
  const picker = outline.querySelector("select");
  const links = outline.querySelectorAll("[data-section]");
  const boundary = outline.offsetHeight + 95;
  let current = null;
  for (const link of links) {
    const target = document.getElementById("chapter-" + link.dataset.section);
    if (!target || target.getBoundingClientRect().top > boundary) break;
    current = link;
  }
  const previous = outline.querySelector("[aria-current]");
  if (previous === current) return;
  previous?.removeAttribute("aria-current");
  current?.setAttribute("aria-current", "location");
  picker.value = current?.dataset.section ?? "";
  outline.dispatchEvent(
    new CustomEvent("sectionchange", { detail: picker.value }),
  );
}

export function wireOutline(id, remember) {
  document
    .querySelector(".lessonMap")
    .addEventListener("sectionchange", (e) => remember(e.detail));
  const picker = document.querySelector(".sectionPicker select");
  picker.onchange = () => {
    const path = `#lesson/${id}/${picker.value}`;
    if (location.hash === path) jumpToSection(picker.value);
    else location.hash = path;
  };
  document.querySelector(".sectionPicker button").onclick = () => {
    const heading = document.querySelector(".reader h1");
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
    if (location.hash !== `#lesson/${id}`)
      history.pushState(null, "", `#lesson/${id}`);
    window.scrollTo(0, 0);
    markSection();
  };
  window.addEventListener("scroll", markSection, { passive: true });
  window.addEventListener("resize", markSection);
}

function tableRows(block) {
  return block.split("\n").map((row) =>
    row
      .slice(1, -1)
      .split("|")
      .map((s) => s.trim()),
  );
}

export function markup(text, esc) {
  const inline = (s) => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>");
  return text
    .split("\n\n")
    .map((p) => {
      if (!p.startsWith("|")) return "<p>" + inline(p) + "</p>";
      const [header, , ...rows] = tableRows(p).map((row) => row.map(inline));
      const headings = header.map((s) => `<th scope="col">${s}</th>`).join("");
      const body = rows
        .map(
          ([label, ...cells]) =>
            `<tr><th scope="row">${label}</th>${cells.map((s) => `<td>${s}</td>`).join("")}</tr>`,
        )
        .join("");
      return `<div class="tableScroll" tabindex="0" role="region" aria-labelledby="chapter-worked"><table aria-labelledby="chapter-worked"><thead><tr>${headings}</tr></thead><tbody>${body}</tbody></table></div>`;
    })
    .join("");
}

export function renderChapter(lesson, { esc, syntax, icon }) {
  const { id, chapter } = lesson;
  const link = (part) => `#lesson/${id}/${part}`;
  const title = (part, content) =>
    `<h2 id="chapter-${part}" tabindex="-1"><a href="${link(part)}">${esc(content)}</a></h2>`;
  const { worked, experiment, challenge } = chapter;
  const prose = (s) => markup(s, esc);
  const section = (part, tail = "") =>
    `<section class="lessonPart part-${part}">${title(part, chapter[part].title)}${prose(chapter[part].text)}${tail}</section>`;
  const quick = `<div class="quickCheck">
    <h3>Quick check <span id="quantityPassed" hidden>${icon("circle-check", 19)} Passed</span></h3>
    <div id="quantityPrompt">${prose(worked.question)}</div>
    <form id="quantityForm">
      <input aria-label="Numerical answer" aria-describedby="quantityPrompt" name="quantity" placeholder="Number or fraction" autocomplete="off" maxlength="80" required>
      <button class="primary">Check</button>
    </form>
    <div class="quantityStatus" role="status"></div>
    <details><summary>Show reasoning</summary>
      ${prose("`" + worked.answer + "`" + worked.reason)}
    </details></div>`;
  const name = id + "_experiment.py";
  const code = `<div class="runExperiment">
     <small>Independent CPU experiment · ${esc(experiment.packages)}</small>
     <details><summary>Run this file</summary>
     <p>Download the script and run <code>python ${name}</code> in the download folder using your course environment. This program starts from scratch. The module notebook includes the same code.</p>
     <a href="${link("lab")}">Setup and notebook →</a></details>
    </div><div class="code secondProgram"><div class="row">
    <small>${name}</small>
    <button id="copyExperiment" aria-label="Copy experiment">${icon("copy", 15)} Copy</button>
    <a href="data:text/plain;charset=utf-8,${encodeURIComponent(experiment.code + "\n")}" download="${name}" aria-label="Download experiment">${icon("download", 16)} Download</a>
    </div><pre tabindex="0"><code>${syntax(experiment.code)}</code></pre></div>
    <details id="experimentOutput"><summary>Compare with the experiment output</summary>
    <p>Recorded on CPU with Python 3.12.16 on Apple silicon. Library versions and numerical precision can affect the last digits.</p>
    <pre tabindex="0">Loading example…</pre></details>`;
  const menu = Object.entries(sections).filter(
    ([key]) => key !== "workshop" || lesson.workshop,
  );
  const picker = menu.map(
    ([part, label], index) =>
      `<option value="${part}">0${index + 1} · ${label}</option>`,
  );
  const steps = menu.map(
    ([part, label], index) =>
      `<a data-section="${part}" href="${link(part)}"><span>0${index + 1}</span>${label}</a>`,
  );
  return {
    map: `<div role="navigation" aria-label="In this lesson" class="lessonMap">
      <div class="sectionLinks">${steps.join("")}</div>
      <div class="sectionPicker">
        <select aria-label="Jump to lesson section"><option value="" disabled>In this lesson</option>${picker.join("")}</select>
        <button type="button" aria-label="Top of lesson"><span aria-hidden="true">↑</span> Top</button>
      </div>
    </div>`,
    start: section("idea") + section("worked", quick),
    lab: title("lab", "Python lab"),
    tour: section("walkthrough"),
    next: section("experiment", code + prose(experiment.after)),
    challenge: section(
      "challenge",
      `<details><summary>Get a hint</summary>${prose(challenge.hint)}</details><details><summary>Worked solution</summary>${prose(challenge.solution)}</details>`,
    ),
  };
}

// Parse numbers and simple fractions. Never evaluate learner input as code.
export function gradeQuantity(input, { answer, question }) {
  const parts = input
    .trim()
    .replaceAll("−", "-")
    .split("/")
    .map((s) => s.trim().replace(",", "."));
  if (
    parts.length > 2 ||
    parts.some(
      (s) =>
        !/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(s) ||
        !Number.isFinite(Number(s)) ||
        (Number(s) === 0 && /[1-9]/.test(s.split(/e/i)[0])),
    )
  )
    return null;
  const [top, bottom = 1] = parts.map(Number);
  const value = top / bottom;
  if (!Number.isFinite(value) || (value === 0 && top !== 0)) return null;
  const target = Number(answer);
  const places = answer.split(".")[1]?.length;
  if (places && /round(?:ed)? to /i.test(question))
    return Number(value.toFixed(places)) === target;
  return Math.abs(value - target) <= 4 * Number.EPSILON * Math.abs(target);
}

export function wireCheck(lesson, esc, passed, onPass) {
  const form = document.getElementById("quantityForm");
  if (!form) return;
  const output = form.nextElementSibling;
  const badge = document.getElementById("quantityPassed");
  badge.hidden = !passed;
  const worked = lesson.chapter.worked;
  const clear = () => {
    output.textContent = "";
    delete output.dataset.correct;
  };
  form.oninput = clear;
  form.onsubmit = (event) => {
    event.preventDefault();
    const right = gradeQuantity(form.elements.quantity.value, worked);
    clear();
    if (right === null) {
      output.textContent =
        "Enter a number or fraction such as 3/4, without units or digit grouping.";
      return;
    }
    if (right && badge.hidden) {
      badge.hidden = false;
      onPass();
    }
    output.dataset.correct = String(right);
    output.innerHTML = right
      ? "Correct. Open the reasoning to compare your method."
      : "Try again. " + markup(worked.hint, esc);
  };
}

export function spokenPart(section) {
  if (!section) return [];
  return [
    section.title,
    ...section.text.split("\n\n"),
    section.after,
    section.question,
  ]
    .filter(Boolean)
    .flatMap((p) => {
      const text = p.replaceAll("`", "");
      if (!text.startsWith("|")) return text.split(/(?<=[.!?]) (?=[A-Z])/);
      const [headings, , ...rows] = tableRows(text);
      return [
        "Table.",
        ...rows.map(
          (row) =>
            row.map((cell, i) => headings[i] + " " + cell).join(", ") + ".",
        ),
      ];
    });
}

// Keep hints, answers, student text and raw programs out of narration.
export function listeningGuide(lesson, order) {
  const { chapter, figure, repair, workshop } = lesson;
  return [
    ["Intro", [lesson.title, lesson.lead, lesson.detail]],
    [sections.idea, spokenPart(chapter.idea)],
    [sections.worked, spokenPart(chapter.worked)],
    [sections.figure, ["Interactive figure.", figure.title, figure.prompt]],
    [sections.lab, ["Before you run.", lesson.predict]],
    [sections.walkthrough, spokenPart(chapter.walkthrough)],
    [sections.experiment, spokenPart(chapter.experiment)],
    [sections.debug, ["Debugging exercise.", repair.title, repair.prompt]],
    ...(workshop
      ? [
          [
            sections.workshop,
            [
              ...spokenPart(workshop),
              ...spokenPart(workshop.theory),
              ...spokenPart(workshop.plan),
              "Recorded Python results.",
              ...workshop.rows.map(
                (row) =>
                  row
                    .map((cell, i) => workshop.labels[i] + " " + cell)
                    .join(", ") + ".",
              ),
              ...spokenPart(workshop.interpretation),
              ...spokenPart(workshop.task),
            ],
          ],
        ]
      : []),
    [
      sections.challenge,
      [
        "Try it yourself.",
        lesson.exercise,
        ...spokenPart(chapter.challenge),
        "Knowledge check.",
        lesson.question,
        ...order.map(
          (choice, i) =>
            String.fromCharCode(65 + i) + ". " + lesson.choices[choice],
        ),
      ],
    ],
  ];
}
