import { plate } from "./plates.js";

const num = (i) => String(i + 1).padStart(2, "0");
const link = (i) => "#exercise/" + num(i);
const key = (i) => "module-" + i;
export function exerciseList(root, { modules, state, esc, icon }) {
  const ready = modules.findIndex((_, i) => !state.coded.includes(key(i)));
  const levels = [...new Set(modules.map((m) => m.level))];
  root.innerHTML = `<div class="wrap coding">
  <section class="guide-head">
  <div><div class="kicker">Python · ${modules.length} problems with tests</div>
  <h1>Coding <em>exercises</em></h1>
  <p>Write the missing function. Run the supplied checks, fix a failing case and add a test of your own. Each exercise stands alone and runs on a CPU.</p>
  <div class="row"><a class="primary" href="${link(ready < 0 ? 0 : ready)}">${ready < 0 ? "Revisit exercises" : state.coded.length ? "Next exercise" : "Start coding"} ${icon("arrow-right")}</a>${state.coded.length} / ${modules.length} completed</div>
  <p class="prereq">Try a classic · <a href="#exercise/13">Backpropagation by hand ${icon("arrow-up-right", 15)}</a></p></div>
  <div class="guide-art"><img class="cover" width="1024" height="576" alt="A mechanical arm lowers a missing block into place" src="assets/editions/exercises.webp"></div>
  </section>
  <div class="row exerciseFilters">
    <h2>Problem set</h2>
    <label class="filterTopic">Topic <select id="codingLevel"><option value="">All topics</option>${levels.map((l) => `<option>${esc(l)}</option>`).join("")}</select></label>
    <label><input id="remaining" type="checkbox"> Unfinished only</label>
  </div>
  <div id="problems"></div>
  <section class="endblock"><h2>From tests to projects</h2><p>The checks cover particular inputs. Find a case they miss, estimate memory and runtime, then use your function in a larger experiment.</p><a href="#projects">Choose a semester project →</a></section>
  </div>`;
  const render = () => {
    const level = root.querySelector("#codingLevel").value;
    const hide = root.querySelector("#remaining").checked;
    root.querySelector("#problems").innerHTML =
      levels
        .filter((l) => !level || l === level)
        .map((l) => {
          const rows = modules
            .map((m, i) => {
              const done = state.coded.includes(key(i));
              if (m.level !== l || (hide && done)) return "";
              return `<a href="${link(i)}" class="exerciseRow"><small>${num(i)}</small><span>${esc(m.challenge.title)}<span class="exerciseModule">${esc(m.title)}</span></span>${done ? `<span class="exerciseDone">Done ${icon("circle-check", 17)}</span>` : icon("arrow-up-right", 18)}</a>`;
            })
            .join("");
          return rows ? `<section><h3>${esc(l)}</h3>${rows}</section>` : "";
        })
        .join("") ||
      '<p role="status">You have completed this selection. Clear the filter to practice it again.</p>';
  };
  root.querySelector("#codingLevel").onchange = render;
  root.querySelector("#remaining").onchange = render;
  render();
}

export function exercise(root, id, context) {
  const { modules, state, esc, icon, syntax, repo, external, toggle, toast } =
    context;
  const i = modules.findIndex((_, index) => num(index) === id);
  if (i < 0) return exerciseList(root, context);
  const m = modules[i];
  const task = m.challenge;
  const starter = "exercises/" + id + ".py";
  const notebook = "notebooks/" + id + ".ipynb";
  const colab =
    "https://colab.research.google.com/github/dmoliveira/pytorch-atlas/blob/main/docs/" +
    notebook;
  const code = (src) => `<pre tabindex="0"><code>${syntax(src)}</code></pre>`;
  const status = () => state.coded.includes(key(i));
  root.innerHTML = `<div class="wrap problem">
    <div class="row codingNav">
     <a href="#exercises">${icon("arrow-left", 16)} All exercises</a>
     <label>Problem
     <select id="jumpProblem">${modules.map((item, n) => `<option value="${link(n)}" ${i === n ? "selected" : ""}>${num(n)} · ${esc(item.title)}</option>`).join("")}</select>
     </label>
    </div>
    <div class="problemGrid">
    <article class="reader">
      <div class="kicker">Exercise ${id} · ${esc(m.level)}</div>
      <h1>${esc(task.title)}</h1>
      <p class="lead">${esc(task.prompt)}</p>
      <div class="row codingActions">
        <a class="primary" download="${id}.py" href="${starter}">${icon("download", 17)} Download starter</a>
        <a class="outline" href="${colab}" target="_blank" rel="noopener">Open in Colab ${icon("arrow-up-right", 16)}</a>
      </div>
      <section class="problemCode">
        <h2>Complete the function</h2>
        <p>In the starter file, replace the line with <code>raise PendingExercise</code>. In Colab you can run just the final code cell in the module. It contains the imports and the checks.</p>
        ${code(task.stub)}
        <details class="codingHint"><summary>Show a hint</summary><p>${esc(task.hint)}</p></details>
        <h2>Run the checks</h2>
        <p>From the folder containing the downloaded file, run this command with the <a href="${repo}#-run-your-first-lab" target="_blank" rel="noopener">course libraries</a> installed. Use normal Python settings so assertions stay enabled.</p>
        ${code("python " + id + ".py")}
        <p>An untouched file prints <strong>Pending</strong>. If a test fails, compare the expected and actual values before changing your code. When the checks pass, add one test for a new input.</p>
        <details class="inspectChecks"><summary>Read the starter and its tests</summary><div class="inspectSource" aria-live="polite"></div></details>
        <details class="referenceSolution"><summary>Compare with a working solution</summary>
        ${code(task.answer)}
        <p>${esc(task.why)}</p>
        ${external(repo + "/blob/main/solutions/" + id + ".py", "Full reference program")}
        </details>
      </section>
      <div class="row recordCode">
       <button id="recordExercise" class="outline"></button>
       ${i + 1 < modules.length ? `<a href="${link(i + 1)}">Next exercise ${icon("arrow-right")}</a>` : '<a href="#exercises">View all exercises →</a>'}
      </div>
      <p class="codingPrivacy">Record your own result in <a href="#progress">My progress</a>. This page receives no code or test output.</p>
    </article>
    <aside aria-label="Related material">
      ${plate(i)}
      <div class="problemRead">
      <small>Module ${id}</small><h2>${esc(m.title)}</h2>
      ${m.lessons.map((l) => `<a href="#lesson/${l.id}">${esc(l.title)}</a>`).join("")}
      <div>
      <a href="${notebook}" download>${icon("download", 16)} Notebook</a>
      <a href="#practice/${id}">${icon("circle-check", 16)} Quick review</a>
      ${external(repo + "/discussions/categories/q-a", "Ask for help")}
      </div>
      </div>
    </aside>
    </div>
  </div>`;
  const $ = (s) => root.querySelector(s);
  $("#jumpProblem").onchange = (e) => (location.hash = e.target.value);
  const record = $("#recordExercise");
  function update() {
    record.setAttribute("aria-pressed", status());
    record.innerHTML =
      icon(status() ? "circle-check" : "check", 18) +
      (status() ? "Completed" : "I passed the checks");
  }
  update();
  record.onclick = () => {
    toggle("coded", key(i));
    update();
  };
  const panel = $(".inspectChecks");
  const source = $(".inspectSource");
  panel.ontoggle = async () => {
    if (!panel.open || source.dataset.loaded) return;
    source.dataset.loaded = "true";
    source.textContent = "Loading the starter…";
    try {
      const response = await fetch(starter);
      if (!response.ok) throw Error();
      const text = await response.text();
      if (!panel.isConnected) return;
      source.innerHTML = `<div class="code"><div class="row"><small>${id}.py</small><button type="button">${icon("copy", 15)} Copy file</button></div>${code(text)}</div>`;
      source.querySelector("button").onclick = async () => {
        try {
          await navigator.clipboard.writeText(text);
          toast("Starter copied");
        } catch {
          toast("Download the starter or select its text to copy.");
        }
      };
    } catch {
      source.removeAttribute("data-loaded");
      source.textContent =
        "Could not open the file. Close and reopen this section to retry, or use the notebook.";
    }
  };
}
