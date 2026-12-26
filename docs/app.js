import { demos, mount } from "./playground.js";
import { plate } from "./plates.js";
import { films } from "./films.js";
import { projects } from "./projects.js";
const $ = (s) => document.querySelector(s);
const repo = "https://github.com/dmoliveira/pytorch-atlas",
  forum = repo + "/discussions",
  support = "https://buy.stripe.com/8x200i8bSgVe3Vl3g8bfO00";
const icon = (name, size = 18) =>
  `<svg class="icon" aria-hidden="true" width="${size}" height="${size}"><use href="assets/icons.svg#${name}"/></svg>`;
const esc = (s) =>
  String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const num = (i) => String(i + 1).padStart(2, "0");
const main = $("main"),
  dialog = $("dialog");
const modules = await fetch("course.json")
  .then((r) => r.json())
  .catch(() => {
    main.textContent =
      "Unable to load the lessons. Reload the course or use the Python files on GitHub.";
    throw Error("Course unavailable");
  });
const lessons = modules.flatMap((m, i) =>
  m.lessons.map((l, j) => ({ ...l, i, j })),
);
const findLesson = (id) => lessons.find((l) => l.id === id);
const keys = lessons.map((l) => l.id),
  moduleKeys = modules.map((_, i) => "module-" + i);
const key = "pytorch-atlas.v1";
const defaults = () => ({
  version: 1,
  done: [],
  saved: [],
  passed: [],
  notes: {},
  last: "",
});
let state = defaults(),
  storage = true,
  filter = "All modules",
  view = "grid",
  timeout,
  voiceToken = 0;
function validate(s) {
  if (
    s?.version !== 1 ||
    !s.notes ||
    typeof s.notes !== "object" ||
    Array.isArray(s.notes) ||
    !["done", "saved", "passed"].every(
      (k) =>
        Array.isArray(s[k]) &&
        s[k].every(
          (id) =>
            keys.includes(id) || (k === "saved" && moduleKeys.includes(id)),
        ),
    ) ||
    Object.entries(s.notes).some(
      ([k, v]) => !keys.includes(k) || typeof v !== "string",
    ) ||
    (!keys.includes(s.last) && s.last !== "")
  )
    throw Error("Wrong file format");
  return {
    ...defaults(),
    ...Object.fromEntries(
      ["done", "passed", "saved"].map((k) => [k, [...new Set(s[k])]]),
    ),
    notes: s.notes,
    last: s.last,
  };
}
try {
  if (localStorage.getItem(key))
    state = validate(JSON.parse(localStorage.getItem(key)));
} catch {
  storage = false;
}
function toast(message) {
  $("#toast").textContent = message;
  clearTimeout(timeout);
  timeout = setTimeout(() => ($("#toast").textContent = ""), 3000);
}
function save() {
  try {
    if (storage) localStorage.setItem(key, JSON.stringify(state));
  } catch {
    storage = false;
  }
  if (!storage) toast("Session only. Export your progress to keep it.");
}
function toggle(k, id) {
  const set = new Set(state[k]);
  if (set.has(id)) set.delete(id);
  else set.add(id);
  state[k] = [...set];
  save();
}
const done = (id) => state.done.includes(id);
const count = (i) => modules[i].lessons.filter((l) => done(l.id)).length;
const nextIn = (i) =>
  modules[i].lessons.find((l) => !done(l.id)) || modules[i].lessons[0];
const resume = () =>
  state.last && !done(state.last)
    ? state.last
    : keys.find((id) => !done(id)) || keys[0];
const pct = () => Math.round((state.done.length / keys.length) * 100);
const mark = (id, label) =>
  `<button class="mark square" title="Bookmark ${label}" aria-label="Bookmark ${label}" aria-pressed="${state.saved.includes(id)}" data-mark="${id}">${icon("bookmark", 19)}</button>`;
const brand = `<a href="#home" class="brand"><img width="31" height="33" src="assets/mark.svg" alt="">PyTorch Atlas</a>`;
const external = (url, title) =>
  `<a href="${url}" target="_blank" rel="noopener">${title} ${icon("arrow-up-right", 15)}</a>`;
const head = (k, t, p) =>
  `<div class="pagehead"><div class="kicker">${k}</div><h1>${t}</h1><p>${p}</p></div>`;
function header(page) {
  const link = (id, title) =>
    `<a href="#${id}" ${page === id ? 'aria-current="page"' : ""}>${title}</a>`;
  $("header").innerHTML =
    `<div class="wrap top">${brand}<nav aria-label="Primary">${link("home", "Curriculum")}${link("play", "Playground")}${link("projects", "Projects")}${external(forum, "Community")}</nav>
 <div class="tools"><button id="search" class="square" aria-label="Search lessons" title="Search (/)">${icon("search", 20)}</button>
 <a class="square" aria-label="Bookmarks" title="Bookmarks" href="#saved">${icon("bookmark", 20)}</a>
 <a href="#progress" class="progress" aria-label="My progress, ${pct()}%"><i style="--p:${pct()}%"></i><span>My progress</span></a>
 <button id="menu" class="square" aria-expanded="false" aria-label="Menu">${icon("menu", 22)}</button></div></div>`;
  $("#menu").onclick = () =>
    $("#menu").setAttribute("aria-expanded", $("nav").classList.toggle("open"));
  $("#search").onclick = search;
}
$("footer").innerHTML =
  `<div class="wrap row">${brand}<small>Independent open course by Diego Marinho</small><div class="row">${external(repo, "GitHub")}${external(forum, "Discussions")}${external(support, icon("heart", 15) + " Support")}</div></div>`;
function card(i) {
  const m = modules[i],
    n = count(i),
    time = m.lessons.reduce((s, l) => s + l.minutes, 0);
  return `<article class="card">
 ${plate(i)}<span class="index">MODULE ${num(i)}</span>${mark(moduleKeys[i], m.title)}
 <div class="cardbody"><h3><a href="#lesson/${nextIn(i).id}">${m.title}</a>${icon("arrow-up-right", 20)}</h3>
 <p>${m.intro}</p><div class="meta">${icon("book-open", 15)} ${m.lessons.length} lessons <span></span> ${icon("clock-3", 15)} ${time} min ${n ? `<b>${n}/4 complete</b>` : ""}</div></div></article>`;
}
function catalog() {
  const levels = ["All modules", "Foundations", "Applied", "Advanced"];
  $("#catalog").innerHTML =
    `<div class="row cathead"><h2>Learning path</h2><div class="tabs">${levels.map((s) => `<button aria-pressed="${filter === s}" data-level="${s}">${s}</button>`).join("")}</div>
 <div class="switch">${["grid", "list"].map((v) => `<button class="square" aria-pressed="${view === v}" data-view="${v}" aria-label="${v} view">${icon(v === "grid" ? "grid-2x2" : "list", 18)}</button>`).join("")}</div></div>
 <div class="cards ${view}">${modules.map((m, i) => (filter === levels[0] || m.level === filter ? card(i) : "")).join("")}</div>`;
}
function home() {
  main.innerHTML = `<section class="hero wrap"><div class="intro"><div class="kicker">Interactive deep learning course</div>
 <h1>PyTorch <em>Atlas</em></h1>
 <p>Explore deep learning from tensors to transformers through hands-on Python labs and interactive visualizations.</p>
 <div class="row"><a class="primary" href="#lesson/${resume()}">${state.last ? "Continue learning" : "Start learning"} ${icon("arrow-right")}</a><a class="outline" href="#play">${icon("box", 19)} Open playground</a></div>
 <div class="stats">${icon("layers-3", 17)} 12 modules <span></span> ${icon("book-open", 17)} 48 lessons <span></span> ${icon("flask-conical", 17)} 48 Python labs</div></div>
 <a class="heroart" href="#play/descent" aria-label="FIG. 01 Gradient descent — explore the surface in 3D"><img src="assets/landscape.webp" width="1672" height="941" alt="An orange descent path across a wireframe loss landscape"><div><small>FIG. 01</small> Gradient descent ${icon("arrow-up-right", 15)}</div></a></section>
 <section class="wrap" id="catalog"></section>
 <section class="wrap endblock"><h2>Build with others</h2><p>Bring a learning curve, a broken assumption or a useful experiment to the student community.</p>${external(forum + "/categories/q-a", "Ask a question")} ${external(forum + "/categories/show-and-tell", "Show your work")}</section>`;
  catalog();
}
function lessonRow(id) {
  const l = findLesson(id);
  return `<a class="lessonrow" href="#lesson/${id}" ${location.hash === "#lesson/" + id ? 'aria-current="step"' : ""}>${done(id) ? icon("circle-check") : `<small>${num(l.j)}</small>`}<span>${l.title}</span>${icon("chevron-right", 15)}</a>`;
}
function outline(i) {
  return `<aside><a href="#home" class="back">${icon("arrow-left", 16)} Curriculum</a>
 <small>MODULE ${num(i)} / 12</small><h3>${modules[i].title}</h3><progress value="${count(i)}" max="4"></progress>
 ${modules[i].lessons.map((l) => lessonRow(l.id)).join("")}<div class="other"><label>Jump to module<select id="jump">${modules.map((m, n) => `<option value="${nextIn(n).id}" ${n === i ? "selected" : ""}>${num(n)} · ${m.title}</option>`).join("")}</select></label>
 <a href="notebooks/${num(i)}.ipynb" download>${icon("download")} Module notebook</a>${external(forum + "/categories/q-a", "Get help")}</div></aside>`;
}
function syntax(src) {
  const re =
    /(#[^\n]*|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|\b(?:from|class|return|for|in|as|import|def|if|else|with|try|except|raise|assert|finally|yield|True|False|None|and|or|not)\b|\b\d+(?:\.\d+)?\b)/g;
  return src
    .split(re)
    .map((s, i) =>
      i % 2
        ? `<span class="${/^["']/.test(s) ? "str" : s[0] === "#" ? "comment" : /^\d/.test(s) ? "num" : "kw"}">${esc(s)}</span>`
        : esc(s),
    )
    .join("");
}
function listen(label = "Listen") {
  return `<button class="outline listen" aria-pressed="false">${icon("headphones", 17)} ${label}</button>`;
}
function film(id) {
  const [title, cues] = films[id];
  return `<section class="film"><h3>${title}</h3><video preload="metadata" controls playsinline><source src="media/${id}.mp4" type='video/mp4; codecs="avc1.64001F"'><source src="media/${id}.webm" type='video/webm; codecs="vp9"'><track default src="media/${id}.vtt" kind="captions" srclang="en" label="English"></video>
 <div class="row">${listen("Narrated replay")}<a href="media/${id}.mp4" download>${icon("download", 16)} MP4</a></div>
 <details><summary>Transcript · 24 seconds</summary>${cues.map((c, i) => `<p><b>0:${String(i * 6).padStart(2, "0")}</b> ${c}</p>`).join("")}</details></section>`;
}
function lesson(l) {
  const { i, id } = l,
    m = modules[i],
    n = keys.indexOf(id),
    prev = keys[n - 1],
    next = keys[n + 1];
  state.last = id;
  save();
  const isMac = id === "coreml";
  const order = [0, 1, 2].sort(
    (a, b) => ((a + n * 2 + 1) % 3) - ((b + n * 2 + 1) % 3),
  );
  main.innerHTML = `<div class="wrap lesson">${outline(i)}<article class="reader">
 <div class="row"><small>${m.level} / Lesson ${num(l.j)} of 04 · ${l.minutes} min</small>${listen()}${mark(id, l.title)}</div>
 <h1>${l.title}</h1><p class="lead">${esc(l.lead)}</p><p>${esc(l.detail)}</p>
 <a class="experiment" href="#play/${m.demo}">${icon("box", 21)} Explore ${demos[m.demo][0].toLowerCase()} ${icon("arrow-right")}</a>
 ${films[id] ? film(id) : ""}
 <h2>Python lab</h2>
 <div class="row runlinks">${isMac ? "" : external("https://colab.research.google.com/github/dmoliveira/pytorch-atlas/blob/main/docs/notebooks/" + num(i) + ".ipynb", "Open module in Colab")}<a href="notebooks/${num(i)}.ipynb" download>${icon("download", 16)} Notebook</a></div><details ${n === 0 || l.req ? "open" : ""}><summary>Setup & running instructions</summary>
 <p>${isMac ? "This optional lab requires an Apple silicon Mac. " : ""}Use Python 3.11–3.13. From a local checkout, create a virtual environment, activate it and install the dependencies once. Alternatively, use the module notebook. This website displays Python and runs the visual experiments in JavaScript.</p>
 <pre>git clone ${repo}.git
cd pytorch-atlas
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r ${l.req && !isMac ? "extended" : "requirements"}.txt${isMac ? "\npython -m pip install coremltools==9.0" : ""}
python docs/labs/${id}.py</pre><p>On Windows use <code>py</code> and activate with <code>.venv\\Scripts\\Activate.ps1</code> in PowerShell. ${external(repo + "#readme", "Full setup")}</p></details>
 <div class="code"><div class="row"><small>${id}.py</small><button id="copy">${icon("copy", 15)} Copy</button><a href="labs/${id}.py" download>${icon("download", 16)} Download</a></div><pre tabindex="0"><code>${syntax(l.code)}</code></pre></div>
 <details id="example"><summary>Compare with a recorded run</summary><p>Example output from Python 3.13 and PyTorch 2.16 on Apple silicon. Numerical results and timings can vary by system.</p><pre tabindex="0">Loading example…</pre>${id === "plots" ? '<img src="assets/curves.png" alt="Training and validation error fall rapidly. The best validation error occurs at step 68.">' : ""}</details>
 <h2>Try it yourself</h2><p>${esc(l.exercise)}</p>
 <details><summary>Show worked answer</summary><p>${esc(l.answer)}</p></details>
 <section class="quiz"><h2>Knowledge check ${state.passed.includes(id) ? icon("circle-check", 23) : ""}</h2><p>${esc(l.question)}</p>
 ${order.map((k, j) => `<button data-answer="${k}"><small>${"ABC"[j]}</small>${esc(l.choices[k])}</button>`).join("")}<div role="status" id="feedback"></div></section>
 <label class="notes">My notes<textarea placeholder="What did you predict? What changed?" rows="4"></textarea></label>
 <small>Saved in this browser · <a href="#progress">Export progress</a></small>
 <div class="reading">${external(l.ref, "Further reading")} ${external(forum + "/categories/show-and-tell", "Share a result")}</div>
 <div class="row finish">${prev ? `<a href="#lesson/${prev}">${icon("arrow-left")} Previous</a>` : ""}<button class="outline" id="done">${icon("check")} ${done(id) ? "Completed" : "Mark complete"}</button><a class="primary" href="${next ? "#lesson/" + next : "#projects"}">${next ? "Next lesson" : "Projects"} ${icon("arrow-right")}</a></div></article></div>`;
  $("#example").ontoggle = async (event) => {
    const panel = event.currentTarget;
    if (!panel.open) return;
    const output = panel.querySelector("pre");
    try {
      const data = await fetch("results.json").then((r) => r.json());
      output.textContent = data[id] || "Run the lab to see this result.";
    } catch {
      output.textContent =
        "Example unavailable. Download and run the lab to check the output.";
    }
  };
  $("#jump").onchange = (evt) => (location.hash = "lesson/" + evt.target.value);
  $("#copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText(l.code);
      toast("Python copied");
    } catch {
      toast("Select the code to copy it manually.");
    }
  };
  $("textarea").value = state.notes[id] || "";
  $("textarea").oninput = (e) => {
    if (e.target.value) state.notes[id] = e.target.value;
    else delete state.notes[id];
    save();
  };
  $("#done").onclick = () => {
    toggle("done", id);
    $("#done").innerHTML =
      icon("check") + (done(id) ? " Completed" : " Mark complete");
    $("aside progress").value = count(i);
    $(".lessonrow[aria-current] > :first-child").outerHTML = done(id)
      ? icon("circle-check")
      : `<small>${num(l.j)}</small>`;
    header("home");
    toast(done(id) ? "Lesson complete" : "Lesson marked incomplete");
  };
  document.querySelectorAll("[data-answer]").forEach(
    (btn) =>
      (btn.onclick = () => {
        const ok = btn.dataset.answer === "0";
        btn.className = ok ? "right" : "wrong";
        $("#feedback").textContent = ok
          ? "Correct. " + l.why
          : "Try again. " + l.why;
        if (ok && !state.passed.includes(id)) {
          state.passed.push(id);
          save();
          $(".quiz h2").insertAdjacentHTML(
            "beforeend",
            icon("circle-check", 23),
          );
        }
      }),
  );
  $(".reader .listen").onclick = (e) =>
    speak(e.currentTarget, [
      l.title,
      l.lead,
      l.detail,
      "Try it yourself.",
      l.exercise,
      l.question,
    ]);
  wireFilm(id);
}
function stopSpeech() {
  voiceToken++;
  window.speechSynthesis?.cancel();
  document.querySelectorAll('.listen[aria-pressed="true"]').forEach((b) => {
    b.innerHTML = b.dataset.label;
    b.setAttribute("aria-pressed", "false");
  });
}
function speak(button, lines, video) {
  const playing = button.getAttribute("aria-pressed") === "true";
  stopSpeech();
  if (playing) return;
  if (!window.speechSynthesis)
    return toast("Speech is unavailable here. Use the transcript.");
  const token = voiceToken;
  button.dataset.label = button.innerHTML;
  button.textContent = "Stop narration";
  button.setAttribute("aria-pressed", "true");
  const read = (i) => {
    if (token !== voiceToken) return;
    if (i >= lines.length) {
      stopSpeech();
      return;
    }
    if (video) {
      video.pause();
      video.currentTime = i * 6 + 3;
    }
    const u = new SpeechSynthesisUtterance(lines[i]);
    u.lang = "en-US";
    u.onend = () => read(i + 1);
    u.onerror = () => {
      if (token === voiceToken) {
        stopSpeech();
        toast("No voice available. Use the written text.");
      }
    };
    speechSynthesis.speak(u);
  };
  read(0);
}
function wireFilm(id) {
  if (!films[id]) return;
  const v = $("video");
  v.onplay = stopSpeech;
  $(".film .listen").onclick = (evt) =>
    speak(evt.currentTarget, films[id][1], v);
}
function play(id) {
  if (!Object.hasOwn(demos, id)) id = "descent";
  main.innerHTML = `<div class="wrap">${head("Interactive experiments", "Playground", "Change one variable, predict the result and check the diagram. Drag the 3D plots to rotate them.")}
 <div class="pills">${Object.entries(demos)
   .map(
     ([k, [t]]) =>
       `<a href="#play/${k}" ${k === id ? 'aria-current="page"' : ""}>${t}</a>`,
   )
   .join("")}</div>
 <div id="lab"></div>${films[id] ? film(id) : ""}<section class="endblock"><h2>Short films</h2><p>Choose a demonstration. Each has captions, a transcript and browser narration.</p><div class="row">${Object.entries(
   films,
 )
   .map(
     ([k, [title]]) =>
       `<a href="#lesson/${k}">${icon("circle-play")} ${title}</a>`,
   )
   .join("")}</div></section></div>`;
  mount(id, $("#lab"));
  wireFilm(id);
}
function projectPage() {
  main.innerHTML = `<div class="wrap narrow">${head("Eight semester projects", "Projects", "A suggested four-year path. Each semester, extend a lab into an independent investigation and ask a classmate to reproduce it.")}
 ${projects
   .map(
     ([title, ids, brief, plan, submit], i) =>
       `<details class="project" ${i === 0 ? "open" : ""}><summary><small>Year ${Math.floor(i / 2) + 1} · Semester ${1 + (i % 2)}</small>${title}</summary><p>${brief}</p><h3>Investigation</h3><p>${plan}</p><h3>Review criteria</h3><p>${submit}</p><div class="pills">${ids
         .split(" ")
         .map((id) => `<a href="#lesson/${id}">${findLesson(id).title}</a>`)
         .join(
           "",
         )}</div>${i === 5 || i === 6 ? external(repo + "/blob/main/examples/" + (i === 5 ? "next_symbol" : "distributed_fit") + ".py", "Python starter") : ""}${external(forum + "/categories/show-and-tell", "Share your report")}</details>`,
   )
   .join("")}
 <section class="endblock"><h2>Peer review rubric</h2><p>Score each dimension from 0 to 2. A missing result earns 0, partial evidence earns 1 and reproducible evidence earns 2. Review data separation, baseline fairness, code correctness, uncertainty and communication. Include a command you ran and a finding that surprised you.</p>${external(repo + "/blob/main/PROJECTS.md", "Semester schedule and report template")}</section></div>`;
}
function saved() {
  main.innerHTML = `<div class="wrap">${head("Your library", "Bookmarks", "Return to saved modules and lessons. Use the bookmark icon to add or remove an item.")}
 <div class="cards grid">${modules.map((m, i) => (state.saved.includes(moduleKeys[i]) ? card(i) : "")).join("")}</div>
 ${state.saved
   .filter(findLesson)
   .map(
     (id) =>
       `<div class="row savedrow">${lessonRow(id)}${mark(id, findLesson(id).title)}</div>`,
   )
   .join("")}
 ${state.saved.length ? "" : '<a class="primary" href="#home">Browse curriculum →</a>'}</div>`;
}
function progress() {
  main.innerHTML = `<div class="wrap narrow">${head("Student dashboard", "My progress", storage ? "Progress, bookmarks and notes are stored only in this browser. Export a copy before clearing site data or switching devices." : "Storage is unavailable. Export your data before closing this tab.")}
 <div class="summary"><h2>${pct()}% complete</h2><progress value="${state.done.length}" max="${keys.length}"></progress><p>${state.done.length} of 48 lessons · ${state.passed.length} checks passed · ${state.saved.length} bookmarks</p>
 <div class="row"><a class="primary" href="#lesson/${resume()}">Continue ${icon("arrow-right")}</a><button class="outline" id="export">${icon("download")} Export</button><button class="outline" id="import">${icon("upload")} Import</button><input type="file" accept=".json" hidden></div></div>
 ${modules.map((m, i) => `<details><summary>${num(i)} · ${m.title} <small>${count(i)}/4</small></summary>${m.lessons.map((l) => lessonRow(l.id)).join("")}</details>`).join("")}
 <h2>My notes</h2>${
   Object.entries(state.notes)
     .map(
       ([id, n]) =>
         `<h3><a href="#lesson/${id}">${findLesson(id).title}</a></h3><p class="note">${esc(n)}</p>`,
     )
     .join("") ||
   "<p>Use the notes field in a lesson to record your experiments.</p>"
 }</div>`;
  $("#export").onclick = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([JSON.stringify(state, null, 2)], { type: "application/json" }),
    );
    a.download = "pytorch-atlas-progress.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  $("#import").onclick = () => $("input[type=file]").click();
  $("input[type=file]").onchange = async (e) => {
    try {
      const f = e.target.files[0];
      if (!f) return;
      const s = validate(JSON.parse(await f.text()));
      if (
        !confirm(
          "Replace your current progress, notes and bookmarks with this backup?",
        )
      )
        return;
      state = s;
      save();
      render();
      toast(storage ? "Progress restored" : "Restored for this session only");
    } catch {
      toast("This is not a valid PyTorch Atlas backup.");
    } finally {
      e.target.value = "";
    }
  };
}
function search() {
  dialog.innerHTML = `<div class="row finder">${icon("search", 22)}<input type="search" aria-label="Search course" placeholder="Search lessons, topics and libraries…"><button class="square" aria-label="Close">${icon("x")}</button></div><div id="hits"></div>`;
  const input = $("dialog input");
  const update = () => {
    const q = input.value.trim().toLowerCase().split(/\s+/);
    const hit = lessons.filter((l) => {
      const corpus = [
        modules[l.i].title,
        l.title,
        l.lead,
        l.detail,
        l.exercise,
        l.code,
      ]
        .join(" ")
        .toLowerCase();
      return q.every((t) => corpus.includes(t));
    });
    $("#hits").innerHTML =
      hit
        .map(
          (l) =>
            `<a href="#lesson/${l.id}"><small>${num(l.i)} / ${modules[l.i].title}</small>${l.title}</a>`,
        )
        .join("") || "<p>No lessons found. Try “vision” or “GPU”.</p>";
  };
  update();
  dialog.showModal();
  input.focus();
  input.oninput = update;
  input.onkeydown = (e) => {
    if (e.key === "Enter") $("#hits a")?.click();
  };
  dialog.onclick = (e) => {
    if (e.target === dialog || e.target.closest("a,button")) dialog.close();
  };
}
function render() {
  const [page = "home", id] = location.hash.slice(1).split("/");
  stopSpeech();
  const valid = page === "lesson" && findLesson(id);
  header(valid || !page ? "home" : page);
  const routes = { home, play, progress, saved, projects: projectPage };
  if (valid) lesson(valid);
  else if (Object.hasOwn(routes, page)) routes[page](id);
  else home();
  document.title =
    (page === "play"
      ? demos[Object.hasOwn(demos, id) ? id : "descent"][0] + " · "
      : "") +
    ($("main h1")?.textContent || "Course") +
    " · PyTorch Atlas";
  main.focus({ preventScroll: true });
  window.scrollTo(0, 0);
}
document.addEventListener("click", (e) => {
  const el = e.target.closest("button,a");
  if (el?.classList.contains("skip")) {
    e.preventDefault();
    main.focus();
    return;
  }
  if (!el) return;
  if (el.matches("[data-mark]")) {
    const id = el.dataset.mark;
    toggle("saved", id);
    el.setAttribute("aria-pressed", state.saved.includes(id));
    toast(state.saved.includes(id) ? "Bookmark saved" : "Bookmark removed");
    if (location.hash === "#saved") saved();
  }
  if (el.dataset.level) {
    filter = el.dataset.level;
    catalog();
    $(`[data-level="${filter}"]`).focus({ preventScroll: true });
  }
  if (el.dataset.view) {
    view = el.dataset.view;
    catalog();
    $(`[data-view="${view}"]`).focus({ preventScroll: true });
  }
  if (el.closest("nav")) {
    $("nav").classList.remove("open");
    $("#menu").setAttribute("aria-expanded", "false");
  }
  if (el.getAttribute("href") === "#home") {
    filter = "All modules";
    if ($("#catalog")) catalog();
  }
});
document.addEventListener("keydown", (e) => {
  if (e.target.matches("textarea,input,select")) return;
  if (e.key === "/" || ((e.metaKey || e.ctrlKey) && e.key === "k")) {
    e.preventDefault();
    if (!dialog.open) search();
  }
  if (e.key === "Escape") {
    $("nav").classList.remove("open");
    $("#menu").setAttribute("aria-expanded", "false");
  }
});
window.addEventListener("hashchange", render);
window.addEventListener("pagehide", stopSpeech);
render();
