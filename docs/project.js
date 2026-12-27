import { gradeQuantity, markup } from "./chapters.js";
import { plate } from "./plates.js";
import { projects } from "./projects.js";
import { studyLinks } from "./studies.js";

const weeks = (i) => `Weeks ${2 * i + 1}–${2 * i + 2}`;
const term = (i) => `Year ${1 + Math.floor(i / 2)} · Semester ${1 + (i % 2)}`;
const route = (p) => `#project/${p.id}`;
const maxNote = 6000;

// Version-one backups from before the projects have no project records.
export function projectRecords(data = {}) {
  if (!data || typeof data !== "object" || Array.isArray(data))
    throw Error("Invalid project progress");
  const records = {};
  for (const [id, record] of Object.entries(data)) {
    const p = projects.find((p) => p.id === id);
    if (
      !p ||
      !record ||
      typeof record.checked !== "boolean" ||
      !Array.isArray(record.notes) ||
      record.notes.length !== p.steps.length ||
      record.notes.some((s) => typeof s !== "string" || s.length > maxNote) ||
      !Array.isArray(record.done) ||
      record.done.some(
        (i) => !Number.isInteger(i) || i < 0 || i >= p.steps.length,
      )
    )
      throw Error("Invalid project progress");
    records[id] = {
      checked: record.checked,
      notes: [...record.notes],
      done: [...new Set(record.done)],
    };
  }
  return records;
}

function progressText(p, record) {
  const count = record?.done.length || 0;
  return `${count} of ${p.steps.length} milestones${record?.checked ? " · Check passed" : ""}`;
}

export function projectProgress(state, icon) {
  const active = projects.filter((p) => state.projects[p.id]);
  return `<div class="progressProjects"><a href="#projects">${icon("chart-no-axes-column")} Semester projects ${icon("arrow-right", 15)}</a>
    ${active.map((p) => `<div class="row"><a href="${route(p)}">${p.title}</a><span>${progressText(p, state.projects[p.id])}</span></div>`).join("")}</div>`;
}

export function projectLinks(id, icon) {
  return projects
    .filter((p) => p.lessons.includes(id))
    .map(
      (p) =>
        `<a class="projectLink" href="${route(p)}">${icon("chart-no-axes-column")} Project · ${p.title} ${icon("arrow-right", 16)}</a>`,
    )
    .join("");
}

export function projectIndex(
  main,
  { state, findLesson, esc, icon, external, repo, forum },
) {
  main.innerHTML = `<div class="wrap projectIndex">
    <div class="projectIntro">
      <div><div class="kicker">Four years of applied work</div>
      <h1>Semester <em>projects</em></h1>
      <p>Reproduce a Python experiment, then spend twelve weeks testing a claim of your own. Save evidence as you go and take a report to peer review.</p></div>
      <a class="codingEntry" href="#exercises">Shorter coding exercises ${icon("arrow-right", 16)}</a>
    </div>
    <div class="projectGrid">${projects
      .map((p, i) => {
        const record = state.projects[p.id];
        const art = plate(findLesson(p.lessons[0]).i);
        return `<article class="project card">
        ${art}
        <div class="cardbody"><small>${term(i)}</small>
          <h2><a href="${route(p)}">${esc(p.title)}</a>${icon("arrow-up-right", 20)}</h2>
          <p>${esc(p.intro)}</p>
          ${record ? `<div class="projectStatus">${progressText(p, record)}</div>` : ""}
        </div></article>`;
      })
      .join("")}</div>
    <div class="narrow projectStudies">
      <h2>Replay a study</h2><p>Inspect individual predictions and follow the training history.</p>
      <div class="studyLinks">${studyLinks}</div>
      <section class="endblock">
        <h2>Peer review</h2><p>Reproduce a result from a partner’s report. Score data separation, baseline fairness, code correctness, uncertainty and communication from zero to two. Record the command and one finding that surprised you.</p>
        ${external(repo + "/blob/main/PROJECTS.md", "Schedule and review criteria")}
        ${external(forum + "/categories/show-and-tell", "Share a result")}
      </section>
    </div>
  </div>`;
}

// Plot all methods on one scale across the entire experiment. The signed
// differences change with the chosen reference, the observed values do not.
function comparison(p, esc) {
  const select = (name, id, values) =>
    `<label>${esc(name)}<select id="${id}">${values.map((label, i) => `<option value="${i}">${esc(label)}</option>`).join("")}</select></label>`;
  return `<figure class="projectResults">
    <figcaption>${esc(p.metric)}</figcaption>
    <div class="row">
      ${select(
        p.labels[0],
        "projectSetting",
        p.rows.map((r) => r[0]),
      )}
      ${select("Compare with", "projectReference", p.labels.slice(1))}
    </div>
    <div class="methodBars" aria-live="polite" aria-atomic="true"></div>
    <details><summary>All measurements</summary>
      <div class="tableScroll" role="region" tabindex="0" aria-label="Recorded project measurements">
        <table aria-label="${esc(p.metric)}"><thead><tr>${p.labels.map((v) => `<th scope="col">${esc(v)}</th>`).join("")}</tr></thead>
          <tbody>${p.rows.map(([name, ...values]) => `<tr><th scope="row">${esc(name)}</th>${values.map((v) => `<td>${v}</td>`).join("")}</tr>`).join("")}</tbody>
        </table>
      </div>
    </details>
  </figure>`;
}

function wireComparison(main, p, esc) {
  const setting = main.querySelector("#projectSetting");
  const reference = main.querySelector("#projectReference");
  const output = main.querySelector(".methodBars");
  const scale = Math.max(...p.rows.flatMap((r) => r.slice(1))) || 1;
  const draw = () => {
    const values = p.rows[setting.selectedIndex].slice(1);
    const base = reference.selectedIndex;
    output.innerHTML = values
      .map((value, i) => {
        const delta = Number((value - values[base]).toFixed(4));
        const label = i === base ? "Reference" : (delta > 0 ? "+" : "") + delta;
        return `<div class="method"><span>${esc(p.labels[i + 1])}</span>
        <span class="meter" aria-hidden="true"><i style="width:${(100 * value) / scale}%"></i></span>
        <b>${value}</b><span class="difference" aria-label="${i === base ? "Reference" : "Difference " + label}">${label}</span></div>`;
      })
      .join("");
  };
  setting.onchange = reference.onchange = draw;
  draw();
}

function report(p, record) {
  const lines = [
    `# ${p.title}`,
    "",
    `[Project brief](https://dmoliveira.github.io/pytorch-atlas/${route(p)})`,
    "",
    "## Reference experiment",
    "",
    `${p.metric}`,
    "",
    `| ${p.labels.join(" | ")} |`,
    "| --- | ---: | ---: | ---: |",
    ...p.rows.map((r) => `| ${r.join(" | ")} |`),
    "",
    "## My investigation",
  ];
  p.steps.forEach((step, i) => {
    const note = record.notes[i].trim();
    if (!note && !record.done.includes(i)) return;
    lines.push(
      "",
      `### ${weeks(i)} · ${step.title}`,
      "",
      record.done.includes(i) ? "Completed" : "In progress",
    );
    // Preserve the student's text literally, including code and angle brackets.
    if (note)
      lines.push(
        "",
        note
          .split(/\r?\n/)
          .map((line) => "    " + line)
          .join("\n"),
      );
  });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([lines.join("\n") + "\n"], { type: "text/markdown" }),
  );
  a.download = `${p.id}-report.md`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function milestones(p, record, prose, esc, icon) {
  const next = p.steps.findIndex((_, i) => !record.done.includes(i));
  return `<section class="milestones">
    <h2 tabindex="-1">Plan your investigation</h2>
    <p>Record your decisions, commands and results in this browser. Mark each milestone when you have the evidence. Download your notes as a report for peer review.</p>
    <div class="row"><span id="projectStatus" role="status">${progressText(p, record)}</span>
      <button class="outline" id="projectReport">${icon("download", 16)} Download report</button>
    </div>
    <progress value="${record.done.length}" max="${p.steps.length}" aria-label="Project milestones"></progress>
    ${p.steps
      .map(
        (step, i) => `<details class="milestone" ${i === next ? "open" : ""}>
      <summary><small>${weeks(i)}</small><span>${esc(step.title)}</span>${icon("circle-check", 19)}</summary>
      ${prose(step.text)}
      <label class="projectNote">My evidence<textarea rows="4" maxlength="${maxNote}" aria-label="${weeks(i)} evidence" placeholder="What did you run? What did you observe?"></textarea></label>
      <label class="projectDone"><input type="checkbox" ${record.done.includes(i) ? "checked" : ""}> Mark milestone complete</label>
    </details>`,
      )
      .join("")}
  </section>`;
}

function wireJournal(main, p, record, state, save) {
  const $ = (s) => main.querySelector(s);
  const update = () => {
    if (record.checked || record.done.length || record.notes.some(Boolean))
      state.projects[p.id] = record;
    else delete state.projects[p.id];
    $("#projectStatus").textContent = progressText(p, record);
    $(".milestones progress").value = record.done.length;
    save();
  };
  main.querySelectorAll(".milestone").forEach((panel, i) => {
    const field = panel.querySelector("textarea");
    field.value = record.notes[i];
    field.oninput = () => {
      record.notes[i] = field.value;
      update();
    };
    const box = panel.querySelector("input");
    box.onchange = () => {
      record.done = box.checked
        ? [...record.done, i]
        : record.done.filter((n) => n !== i);
      update();
    };
  });
  $("#projectReport").onclick = () => report(p, record);
  const form = $("#projectCheck");
  const input = form.querySelector("input");
  const result = form.querySelector('[role="status"]');
  input.oninput = () => {
    result.textContent = "";
    input.removeAttribute("aria-invalid");
  };
  form.onsubmit = (event) => {
    event.preventDefault();
    const right = gradeQuantity(input.value, {
      answer: p.check.answer,
      question: "round to",
    });
    input.setAttribute("aria-invalid", String(!right));
    result.textContent =
      right === null
        ? "Enter a number or fraction."
        : right
          ? "Correct. Compare your reasoning with the solution."
          : "Try again. Check the units and the reference column.";
    if (right && !record.checked) {
      record.checked = true;
      $("#projectPassed").hidden = false;
      update();
    }
  };
}

export function projectPage(main, id, tools) {
  const { state, save, esc, icon, external, repo, forum, findLesson, syntax } =
    tools;
  const p = projects.find((p) => p.id === id);
  if (!p) return projectIndex(main, tools);
  const index = projects.indexOf(p);
  const record = state.projects[id] || {
    checked: false,
    notes: p.steps.map(() => ""),
    done: [],
  };
  const prose = (text) => markup(text, esc);
  const section = ({ title, text }) => `<h2>${esc(title)}</h2>${prose(text)}`;
  const check = p.check;
  const script = `projects/${id}.py`;
  const notebook = `projects/${id}.ipynb`;
  const colab =
    "https://colab.research.google.com/github/dmoliveira/pytorch-atlas/blob/main/docs/";
  main.innerHTML = `<article class="wrap narrow investigation">
    <a class="back" href="#projects">${icon("arrow-left", 16)} Projects</a>
    <div class="kicker">${term(index)}</div>
    <h1>${esc(p.title)}</h1>
    <p class="lead">${esc(p.intro)}</p>
    <div class="row projectFiles">
      <a class="primary" href="${notebook}" download>${icon("download", 16)} Notebook</a>
      <a class="outline" href="${script}" download>${icon("download", 16)} Python</a>
      ${external(colab + notebook, "Open in Colab")}
      <button id="seeMilestones">${record.done.length || record.notes.some(Boolean) ? "Continue investigation" : "View milestones"} ${icon("chevron-down", 16)}</button>
    </div>
    <details class="projectLessons"><summary>Related lessons</summary>
      <div class="pills">${p.lessons.map((slug) => `<a href="#lesson/${slug}">${esc(findLesson(slug).title)}</a>`).join("")}</div>
    </details>
    ${section(p.design)}
    ${id === "vision" ? `<p class="projectCredit">Digits by E. Alpaydin and C. Kaynak, <a href="https://doi.org/10.24432/C50P49">UCI Machine Learning Repository</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></p>` : ""}
    ${section(p.lab)}
    <details class="projectSource"><summary>Inspect and run the Python file</summary>
      <p>Install the <a href="${repo}#-run-your-first-lab">course requirements</a> and run <code>python ${id}.py</code> in the download folder. Add <code>--reveal</code> after making your prediction.</p>
      <pre tabindex="0"><code>Loading Python…</code></pre>
    </details>
    ${comparison(p, esc)}
    ${section(p.analysis)}
    <section class="projectQuestion">
      <h2>${esc(check.title)} <span id="projectPassed" ${record.checked ? "" : "hidden"}>${icon("circle-check", 17)} Passed</span></h2>
      <form id="projectCheck">
        <label for="projectAnswer">${esc(check.prompt)}</label>
        <div class="row"><input id="projectAnswer" maxlength="80" autocomplete="off" placeholder="Number or fraction" required><button class="primary">Check</button></div>
        <span role="status"></span>
      </form>
      <details><summary>Hint</summary>${prose(check.hint)}</details>
      <details><summary>Worked solution</summary>${prose(check.solution)}</details>
    </section>
    ${milestones(p, record, prose, esc, icon)}
    <div class="row projectFoot">
      ${external(forum + "/categories/show-and-tell", "Share your work")}
      ${external(repo + "/blob/main/PROJECTS.md", "Peer review guide")}
      <a href="#progress">My progress ${icon("arrow-right", 16)}</a>
    </div>
  </article>`;
  wireComparison(main, p, esc);
  wireJournal(main, p, record, state, save);
  main.querySelector("#seeMilestones").onclick = () => {
    const heading = main.querySelector(".milestones h2");
    heading.focus({ preventScroll: true });
    heading.scrollIntoView({ block: "start" });
  };
  const source = main.querySelector(".projectSource");
  source.ontoggle = async () => {
    if (!source.open || source.dataset.loaded) return;
    const code = source.querySelector("pre code");
    try {
      const response = await fetch(script);
      if (!response.ok) throw Error("Missing project file");
      code.innerHTML = syntax(await response.text());
      source.dataset.loaded = "true";
    } catch {
      code.textContent =
        "Open the downloaded Python file to inspect this program.";
    }
  };
}
