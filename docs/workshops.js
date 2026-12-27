// The tables come from the downloadable Python programs. Only comparisons
// and numerical answer checking run in the page.
import { gradeQuantity, markup } from "./chapters.js";

function row(values, target, esc) {
  return `<tr><th scope="row">${esc(values[0])}</th>${values
    .slice(1)
    .map(
      (value, i) =>
        `<td ${i + 1 === target ? 'class="target"' : ""}>${value}</td>`,
    )
    .join("")}</tr>`;
}

function table(workshop, esc) {
  const { labels, rows, target } = workshop;
  const inputs = rows
    .map(([setting], i) => `<option value="${i}">${esc(setting)}</option>`)
    .join("");
  return `<div class="workshopData">
    <div class="tableScroll" tabindex="0" role="region" aria-label="Recorded workshop measurements">
      <table>
        <caption>Recorded Python results</caption>
        <thead><tr>${labels
          .map(
            (h, i) =>
              `<th scope="col" ${i === target ? 'class="target"' : ""}>${esc(h)}</th>`,
          )
          .join("")}</tr></thead>
        <tbody>${rows.map((values) => row(values, target, esc)).join("")}</tbody>
      </table>
    </div>
    <div class="comparison">
      <div class="row">
        <label>From<select aria-label="Compare from ${esc(labels[0])}">${inputs}</select></label>
        <label>To<select aria-label="Compare to ${esc(labels[0])}">${inputs}</select></label>
        <span>Change</span>
      </div>
      <dl aria-live="polite" aria-atomic="true"></dl>
    </div>
  </div>`;
}

function imagePanels(views, esc) {
  if (!views) return "";
  const grids = Object.entries(views);
  const values = grids.flatMap(([, rows]) => rows.flat());
  const low = Math.min(0, ...values);
  const high = Math.max(0, ...values);
  const limit = Math.max(Math.abs(low), high) || 1;
  const describe = (x) => String(Number(x.toPrecision(5)));
  const tile = (v, r, c) => {
    const hue = low < 0 ? (v < 0 ? "187 64 26" : "24 86 154") : "21 40 62";
    return `<i title="Row ${r}, column ${c} · ${describe(v)}" style="background:rgb(${hue} / ${Math.abs(v) / limit})"></i>`;
  };
  const panels = grids
    .map(
      ([name, rows]) => `<figure>
    <figcaption>${esc(name)}</figcaption>
    <div class="pixelGrid" aria-hidden="true" style="grid-template-columns:repeat(${rows[0].length},1fr)">
      ${rows.map((row, r) => row.map((v, c) => tile(v, r, c)).join("")).join("")}
    </div>
    <details><summary>Pixel values</summary><pre tabindex="0" aria-label="${esc(name)} values">${rows.map((row) => row.map(describe).join("  ")).join("\n")}</pre></details>
  </figure>`,
    )
    .join("");
  return `<div class="workshopImages">
    <div class="pixelPanels">${panels}</div>
    <small>Shared scale · ${low < 0 ? "Orange for negative values, blue for positive values. " : ""}White is zero. Darkest intensity represents magnitude ${describe(limit)}.</small>
  </div>`;
}

export function renderWorkshop(lesson, module, { esc, syntax, icon }) {
  const { workshop: w, id, j } = lesson;
  if (!w) return "";
  const name = id + "_workshop.py";
  const following = module.lessons[j + 1];
  const prose = (text) => markup(text, esc);
  const part = (s) => `<h3>${esc(s.title)}</h3>${prose(s.text)}`;
  const answer = String(w.probe[w.target]);
  const decimals = answer.split(".")[1]?.length;
  const precision = decimals
    ? ` · Round to ${decimals} decimal ${decimals === 1 ? "place" : "places"}`
    : "";
  return `<section class="workshop lessonPart" aria-labelledby="chapter-workshop">
    <small>Workshop · ${esc(module.project)}</small>
    <h2 tabindex="-1" id="chapter-workshop"><a href="#lesson/${id}/workshop">${esc(w.title)}</a></h2>
    ${prose(w.text)}
    ${part(w.theory)}
    ${part(w.plan)}
    <details class="workshopProgram">
      <summary>Inspect and run the Python program</summary>
      <p>Download the file and run <code>python ${name}</code> in your course environment. The program computes the table and the new case. Edit the inputs to run a different comparison.</p>
      <div class="code"><div class="row"><small>${name}</small>
        <button id="copyWorkshop" type="button" aria-label="Copy workshop program">${icon("copy", 15)} Copy</button>
        <a download="${name}" aria-label="Download workshop program" href="data:text/plain;charset=utf-8,${encodeURIComponent(w.code + "\n")}">${icon("download", 15)} Download</a></div>
        <pre tabindex="0"><code>${syntax(w.code)}</code></pre></div>
    </details>
    ${imagePanels(w.views, esc)}
    ${table(w, esc)}
    ${part(w.interpretation)}
    <section class="workshopTask">
      <div class="row"><small>New case · ${esc(w.labels[0])} ${esc(w.probe[0])}</small>
        <span id="workshopPassed" hidden>${icon("circle-check", 16)} Passed</span></div>
      ${part(w.task)}
      <form id="workshopForm">
        <label for="workshopValue">${esc(w.labels[w.target])}${precision}</label>
        <div class="row"><input id="workshopValue" autocomplete="off" maxlength="80" placeholder="Number or fraction" required>
          <button type="submit" class="primary">Check</button></div>
      </form>
      <div role="status" id="workshopFeedback"></div>
      <details><summary>Get a hint</summary>${prose(w.hint)}</details>
      <details id="workshopSolution"><summary>Worked solution</summary>
        <dl>${w.labels.map((label, i) => `<div><dt>${esc(label)}</dt><dd>${esc(w.probe[i])}</dd></div>`).join("")}</dl>
        ${prose(w.solution)}
      </details>
    </section>
    ${
      following
        ? `<a class="nextWorkshop" href="#lesson/${following.id}/workshop">Next workshop · ${esc(following.workshop.title)} ${icon("arrow-right", 16)}</a>`
        : `<a class="nextWorkshop" href="#exercise/${String(lesson.i + 1).padStart(2, "0")}">Module coding exercise ${icon("arrow-right", 16)}</a>`
    }
  </section>`;
}

export function wireWorkshop(workshop, passed, onPass) {
  const panel = document.querySelector(".workshop");
  const [from, to] = panel.querySelectorAll("select");
  const change = panel.querySelector(".comparison dl");
  const { rows, labels, probe, target } = workshop;
  to.selectedIndex = rows.length - 1;
  function compare() {
    const before = rows[from.selectedIndex];
    const after = rows[to.selectedIndex];
    change.replaceChildren();
    for (let i = 1; i < labels.length; i++) {
      const item = document.createElement("div");
      const label = document.createElement("dt");
      const value = document.createElement("dd");
      const delta = Number((after[i] - before[i]).toPrecision(10));
      label.textContent = labels[i];
      value.textContent = (delta > 0 ? "+" : "") + delta;
      item.append(label, value);
      change.append(item);
    }
  }
  from.onchange = to.onchange = compare;
  compare();

  const badge = panel.querySelector("#workshopPassed");
  badge.hidden = !passed;
  const form = panel.querySelector("form");
  const value = panel.querySelector("input");
  const feedback = panel.querySelector("#workshopFeedback");
  value.oninput = () => {
    feedback.textContent = "";
  };
  form.onsubmit = (event) => {
    event.preventDefault();
    const result = gradeQuantity(value.value, {
      answer: String(probe[target]),
      question: "round to",
    });
    if (result === null)
      feedback.textContent = "Enter a number or fraction without units.";
    else if (!result)
      feedback.textContent =
        "Try again. Check the new setting and the units of the highlighted column.";
    else {
      feedback.textContent =
        "Correct. Open the worked solution to compare the other measurements and your reasoning.";
      if (badge.hidden) {
        badge.hidden = false;
        onPass();
      }
    }
    feedback.dataset.correct = String(result === true);
  };
}
