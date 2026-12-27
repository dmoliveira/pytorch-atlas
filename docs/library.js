import { normalize } from "./search.js";
import { plate } from "./plates.js";

const activities = {
  lessons: ["Full lessons", (l) => l.chapter.idea.title],
  worked: ["Worked examples", (l) => l.chapter.worked.title],
  figure: ["Interactive figures", (l) => l.figure.title],
  lab: ["Python labs", (l) => l.predict],
  walkthrough: ["Code tours", (l) => l.chapter.walkthrough.title],
  experiment: ["Experiments", (l) => l.chapter.experiment.title],
  debug: ["Debugging exercises", (l) => l.repair.title],
  workshop: ["Workshops", (l) => l.workshop.title],
  apply: ["Application problems", (l) => l.application.title],
  challenge: ["Practice problems", (l) => l.chapter.challenge.title],
  quiz: ["Knowledge checks", (l) => l.question],
};
const num = (i) => String(i + 1).padStart(2, "0");

export function library(main, activity, { modules, state, icon, esc, mark }) {
  const tracks = [...new Set(modules.map((m) => m.level))];
  const options = Object.entries(activities).map(
    ([id, [name]]) => `<option value="${id}">${name}</option>`,
  );
  main.innerHTML = `<div class="wrap library">
    <a class="back" href="#home">${icon("arrow-left", 16)} Curriculum</a>
    <div class="shelfHeading"><div><div class="kicker">Study by topic</div><h1>Lesson <em>library</em></h1></div>
      <p>Read a full lesson or focus on one activity. Search for a workshop, revisit a bookmark or filter for unfinished work.</p></div>
    <div class="shelfControls">
      <label>Activity<select id="shelfActivity">${options.join("")}</select></label>
      <label>Path<select id="shelfTrack"><option value="">All paths</option>${tracks.map((t) => `<option>${esc(t)}</option>`).join("")}</select></label>
      <label>Progress<select id="shelfState"><option value="">All</option><option value="open">Unfinished</option><option value="finished">Completed</option><option value="saved">Bookmarked lessons</option></select></label>
      <label>Topic<input type="search" maxlength="100" placeholder="Title, author or tool"></label>
    </div>
    <div class="shelfCount"><span role="status"></span><button type="button">Clear filters</button></div>
    <div class="shelfResults"></div></div>`;

  const root = main.querySelector(".library");
  const [kind, track, progress] = root.querySelectorAll("select");
  const field = root.querySelector("input");
  const result = root.querySelector(".shelfResults");
  const clear = root.querySelector(".shelfCount button");
  kind.value = Object.hasOwn(activities, activity) ? activity : "lessons";
  // The URL contains only public activity names. Keep personal filters local.
  const from = history.state?.shelf;
  if (from) {
    if (tracks.includes(from.track)) track.value = from.track;
    if (typeof from.query === "string" && from.query.length <= 100)
      field.value = from.query;
    if (["open", "finished", "saved"].includes(from.progress))
      progress.value = from.progress;
  }
  const covers = modules.map((_, i) => plate(i));
  function draw() {
    const k = kind.value;
    const [, topic] = activities[k];
    const [records, unit] = {
      debug: [state.repaired, "debugging exercise"],
      workshop: [state.investigated, "workshop check"],
      apply: [state.applied, "application problem"],
      worked: [state.calculated, "numerical check"],
      quiz: [state.passed, "knowledge check"],
    }[k] || [state.done, "lesson"];
    const terms = normalize(field.value).split(" ").filter(Boolean);
    let count = 0;
    let finished = 0;
    const items = modules.map((m, i) => {
      if (track.value && track.value !== m.level) return "";
      const rows = m.lessons
        .map((l, j) => {
          const complete = records.includes(l.id);
          if (
            (progress.value === "open" && complete) ||
            (progress.value === "finished" && !complete) ||
            (progress.value === "saved" && !state.saved.includes(l.id))
          )
            return "";
          const title = topic(l);
          const index = normalize(
            [
              l.id,
              l.title,
              title,
              m.title,
              m.project,
              l.credit,
              m.level,
              l.req,
              l.chapter.experiment.packages,
              k === "quiz" ? l.review.variant.question : "",
            ].join(" "),
          );
          if (!terms.every((term) => index.includes(term))) return "";
          count++;
          if (complete) finished++;
          const link = "#lesson/" + l.id + (k === "lessons" ? "" : "/" + k);
          return `<li><a href="${link}">
          ${complete ? `<span class="shelfDone" role="img" aria-label="Completed ${unit}">${icon("circle-check", 19)}</span>` : `<small>${num(j)}</small>`}
          <span><strong>${esc(k === "lessons" ? l.title : title)}</strong>
            <span>${esc(k === "lessons" ? title : l.title)}</span></span>
          ${icon("arrow-up-right", 17)}
        </a>${mark(l.id, esc(l.title))}</li>`;
        })
        .join("");
      if (!rows) return "";
      return `<section class="shelfModule"><div>
        ${covers[i]}<small>${num(i)} · ${esc(m.level)}</small>
        <h2>${esc(m.title)}</h2>
        <a download href="notebooks/${num(i)}.ipynb">${icon("download", 15)} Notebook</a>
        <a href="#exercise/${num(i)}">Coding exercise ${icon("arrow-right", 14)}</a>
      </div><ol>${rows}</ol></section>`;
    });
    result.innerHTML = count
      ? items.join("")
      : "<p>No matching lessons. Try another path or clear your filters.</p>";
    root.querySelector('[role="status"]').textContent =
      `${count} ${count === 1 ? "result" : "results"} · ${finished} ${unit}${finished === 1 ? "" : "s"} ${k === "debug" ? "solved" : "complete"}`;
    clear.disabled = !(track.value || progress.value || field.value);
  }
  function select() {
    history.replaceState(
      {
        shelf: {
          track: track.value,
          progress: progress.value,
          query: field.value,
        },
      },
      "",
      "#library" + (kind.value === "lessons" ? "" : "/" + kind.value),
    );
    draw();
  }
  kind.onchange = track.onchange = progress.onchange = select;
  field.oninput = select;
  clear.onclick = () => {
    field.value = track.value = progress.value = "";
    select();
    field.focus();
  };
  result.onclick = (event) => {
    const button = event.target.closest("[data-mark]");
    if (!button || progress.value !== "saved") return;
    // The shared bookmark handler on document updates the saved list.
    const index = [...result.querySelectorAll("[data-mark]")].indexOf(button);
    requestAnimationFrame(() => {
      if (!root.isConnected) return;
      draw();
      const buttons = result.querySelectorAll("[data-mark]");
      (buttons[index] || buttons[buttons.length - 1] || progress).focus();
    });
  };
  draw();
}
