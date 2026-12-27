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
  apply: "Apply",
  challenge: "Practice",
  quiz: "Quiz",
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

export function inline(text, esc) {
  return esc(text)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/^\*\*(-?\d+(?:\.\d+)?)\*\*/, "<strong>$1</strong>");
}

export function markup(text, esc, tableHeading = "chapter-worked") {
  const format = (s) => inline(s, esc);
  return text
    .split("\n\n")
    .map((p) => {
      if (!p.startsWith("|")) return "<p>" + format(p) + "</p>";
      const [header, , ...rows] = tableRows(p).map((row) => row.map(format));
      const headings = header.map((s) => `<th scope="col">${s}</th>`).join("");
      const body = rows
        .map(
          ([label, ...cells]) =>
            `<tr><th scope="row">${label}</th>${cells.map((s) => `<td>${s}</td>`).join("")}</tr>`,
        )
        .join("");
      return `<div class="tableScroll" tabindex="0" role="region" aria-labelledby="${tableHeading}"><table aria-labelledby="${tableHeading}"><thead><tr>${headings}</tr></thead><tbody>${body}</tbody></table></div>`;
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
  const menu = Object.entries(sections);
  const picker = menu.map(
    ([part, label], index) =>
      `<option value="${part}">${String(index + 1).padStart(2, "0")} · ${label}</option>`,
  );
  const steps = menu.map(
    ([part, label], index) =>
      `<a data-section="${part}" href="${link(part)}"><span>${String(index + 1).padStart(2, "0")}</span>${label}</a>`,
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
    apply: renderApplication(lesson, { esc, syntax, icon }),
    challenge: section(
      "challenge",
      `<details><summary>Get a hint</summary>${prose(challenge.hint)}</details><details><summary>Worked solution</summary>${prose(challenge.solution)}</details>`,
    ),
  };
}

export function renderQuiz(lesson, order, { esc, icon }, passed) {
  const { setup, variant } = lesson.review;
  const choices = (card, key, shift) =>
    order
      .map((n, i) => {
        const index = (n + shift) % 3;
        return `<button type="button" data-${key}="${index}" aria-pressed="false"><small>${"ABC"[i]}</small><span>${inline(card.choices[index], esc)}</span></button>`;
      })
      .join("");
  return `<section class="quiz lessonQuiz">
    <h2 id="chapter-quiz" tabindex="-1"><a href="#lesson/${lesson.id}/quiz">Knowledge check</a> <span id="quizPassed" ${passed ? "" : "hidden"}>${icon("circle-check", 21)} Passed</span></h2>
    <p>${inline(setup, esc)}</p>
    <p class="quizQuestion">${inline(lesson.question, esc)}</p>
    ${choices(lesson, "answer", 0)}
    <div role="status" id="feedback"></div>
    <details class="quizVariant">
      <summary>Try another case</summary>
      <p class="quizQuestion">${inline(variant.question, esc)}</p>
      ${choices(variant, "variant", 1)}
      <div role="status" id="variantFeedback"></div>
    </details>
  </section>`;
}

export function wireQuiz(lesson, esc, onPass) {
  const badge = document.getElementById("quizPassed");
  const connect = (key, hints, reason, output, passed) => {
    const buttons = document.querySelectorAll(`[data-${key}]`);
    for (const button of buttons) {
      button.onclick = () => {
        const index = Number(button.dataset[key]);
        for (const other of buttons) {
          other.classList.remove("right", "wrong");
          other.setAttribute("aria-pressed", String(other === button));
        }
        button.classList.add(index === 0 ? "right" : "wrong");
        output.innerHTML =
          index === 0
            ? "Correct. " + inline(reason, esc)
            : "Try again. " + inline(hints[index - 1], esc);
        if (index === 0) passed?.();
      };
    }
  };
  connect(
    "answer",
    lesson.review.hints,
    lesson.why,
    document.getElementById("feedback"),
    () => {
      if (badge.hidden) {
        badge.hidden = false;
        onPass();
      }
    },
  );
  const { variant } = lesson.review;
  connect(
    "variant",
    variant.hints,
    variant.why,
    document.getElementById("variantFeedback"),
  );
}

function renderApplication(lesson, { esc, syntax, icon }) {
  const { application: problem, id } = lesson;
  const prose = (text) => markup(text, esc, "chapter-apply");
  const questions = problem.steps.map((step, i) => {
    const places = step.answer.split(".")[1]?.length;
    const rounding = places
      ? ` · Round to ${places} decimal ${places === 1 ? "place" : "places"}`
      : "";
    return `<div class="applyStep">
      <h3>${esc(step.label)}</h3>
      <div id="applyPrompt${i}">${prose(step.question)}</div>
      <div class="row">
        <input aria-label="${esc(step.label)}${rounding}" aria-describedby="applyPrompt${i}" autocomplete="off" maxlength="80" placeholder="Number or fraction">
        <span role="status"></span>
      </div>
      ${places ? `<small>Round to ${places} decimal ${places === 1 ? "place" : "places"}</small>` : ""}
      <details><summary>Hint</summary>${prose(step.hint)}</details>
    </div>`;
  });
  return `<section class="lessonPart application" aria-labelledby="chapter-apply">
    <div class="row"><small>Apply what you learned</small><span id="applyPassed" hidden>${icon("circle-check", 16)} Passed</span></div>
    <h2 id="chapter-apply" tabindex="-1"><a href="#lesson/${id}/apply">${esc(problem.title)}</a></h2>
    ${prose(problem.text)}
    <form id="applyForm">${questions.join("")}<button class="primary">Check both answers</button></form>
    <details class="applicationSolution"><summary>Worked solution</summary>
      ${prose(problem.solution)}
      <div class="code"><div class="row"><small>Python check</small>
      <button type="button" id="copyApplication" aria-label="Copy Python check">${icon("copy", 15)} Copy</button></div>
      <pre tabindex="0"><code>${syntax(problem.code)}</code></pre></div>
    </details>
  </section>`;
}

export function wireApplication(problem, passed, onPass) {
  const form = document.getElementById("applyForm");
  const badge = document.getElementById("applyPassed");
  badge.hidden = !passed;
  const fields = [...form.querySelectorAll("input")];
  const messages = [...form.querySelectorAll('[role="status"]')];
  fields.forEach((field, i) => {
    field.oninput = () => {
      messages[i].textContent = "";
      field.removeAttribute("aria-invalid");
    };
  });
  form.onsubmit = (event) => {
    event.preventDefault();
    const results = fields.map((field, i) => {
      const result = gradeQuantity(field.value, {
        answer: problem.steps[i].answer,
        question: "round to",
      });
      messages[i].textContent =
        result === null
          ? "Enter a number or fraction."
          : result
            ? "Correct"
            : "Try again";
      field.setAttribute("aria-invalid", String(!result));
      return result;
    });
    if (results.every(Boolean) && badge.hidden) {
      badge.hidden = false;
      onPass();
    }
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
    [
      sections.workshop,
      [
        ...spokenPart(workshop),
        ...spokenPart(workshop.theory),
        ...spokenPart(workshop.plan),
        "Recorded Python results.",
        ...workshop.rows.map(
          (row) =>
            row.map((cell, i) => workshop.labels[i] + " " + cell).join(", ") +
            ".",
        ),
        ...spokenPart(workshop.interpretation),
        ...spokenPart(workshop.task),
      ],
    ],
    [
      sections.apply,
      [
        ...spokenPart(lesson.application),
        ...lesson.application.steps.flatMap((step) => [
          step.label,
          step.question,
        ]),
      ],
    ],
    [
      sections.challenge,
      ["Try it yourself.", lesson.exercise, ...spokenPart(chapter.challenge)],
    ],
    [
      sections.quiz,
      [
        "Knowledge check.",
        lesson.review.setup.replaceAll("`", ""),
        lesson.question,
        ...order.map(
          (choice, i) =>
            String.fromCharCode(65 + i) + ". " + lesson.choices[choice],
        ),
        "Another case.",
        lesson.review.variant.question.replaceAll("`", ""),
        ...order.map(
          (choice, i) =>
            String.fromCharCode(65 + i) +
            ". " +
            lesson.review.variant.choices[(choice + 1) % 3].replaceAll("`", ""),
        ),
      ],
    ],
  ];
}
