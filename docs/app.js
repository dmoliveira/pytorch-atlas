import {
  renderChapter,
  wireCheck,
  wireApplication,
  wireOutline,
  jumpToSection,
  isLessonSection,
  listeningGuide,
} from "./chapters.js";
import { renderRepair, wireRepair } from "./repairs.js";
import { normalize, lessonSearch } from "./search.js";
import { renderFigure, setFrame } from "./figures.js";
import { wireLessonVoice, stopSpeech, wireNarration } from "./narration.js";
import { exerciseList, exercise } from "./coding.js";
import { review, validReviews, queue } from "./review.js";
import { live } from "./live.js";
import { study, studyLinks, studyFrom, boostingCurve } from "./studies.js";
import { challenges } from "./experiments.js";
import { demos, mount } from "./playground.js";
import { plate } from "./plates.js";
import { library } from "./library.js";
import { renderWorkshop, wireWorkshop } from "./workshops.js";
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
  predictions: {},
  reviews: {},
  coded: [],
  solved: [],
  calculated: [],
  repaired: [],
  investigated: [],
  applied: [],
  last: "",
  lastSection: "",
});
let state = defaults(),
  storage = true,
  filter = "All modules",
  view = "grid",
  timeout;
function validate(s) {
  if (
    s?.version !== 1 ||
    !validReviews(s.reviews, keys) ||
    ["calculated", "repaired", "investigated", "applied"].some(
      (key) =>
        s[key] !== undefined &&
        (!Array.isArray(s[key]) || !s[key].every((id) => keys.includes(id))),
    ) ||
    (s.coded !== undefined &&
      (!Array.isArray(s.coded) ||
        !s.coded.every((k) => moduleKeys.includes(k)))) ||
    !s.notes ||
    typeof s.notes !== "object" ||
    Array.isArray(s.notes) ||
    (s.solved !== undefined &&
      (!Array.isArray(s.solved) ||
        !s.solved.every((id) => Object.hasOwn(challenges, id)))) ||
    (s.predictions !== undefined &&
      (!s.predictions ||
        typeof s.predictions !== "object" ||
        Array.isArray(s.predictions) ||
        Object.entries(s.predictions).some(
          ([id, v]) =>
            !keys.includes(id) || typeof v !== "string" || v.length > 1000,
        ))) ||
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
    (s.lastSection !== undefined &&
      s.lastSection !== "" &&
      !isLessonSection(s.lastSection)) ||
    (!keys.includes(s.last) && s.last !== "")
  )
    throw Error("Wrong file format");
  return {
    ...defaults(),
    ...Object.fromEntries(
      ["done", "passed", "saved"].map((k) => [k, [...new Set(s[k])]]),
    ),
    notes: s.notes,
    predictions: s.predictions || {},
    reviews: s.reviews || {},
    coded: [...new Set(s.coded || [])],
    solved: [...new Set(s.solved || [])],
    calculated: [...new Set(s.calculated || [])],
    repaired: [...new Set(s.repaired || [])],
    investigated: [...new Set(s.investigated || [])],
    applied: [...new Set(s.applied || [])],
    last: s.last,
    lastSection: s.lastSection || "",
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
function resume() {
  if (!state.last) return keys.find((id) => !done(id)) || keys[0];
  if (!done(state.last))
    return state.last + (state.lastSection ? "/" + state.lastSection : "");
  const index = keys.indexOf(state.last);
  return (
    keys.slice(index + 1).find((id) => !done(id)) ||
    keys.find((id) => !done(id)) ||
    keys[0]
  );
}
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
    `<div class="wrap top">${brand}<nav aria-label="Primary">${link("home", "Curriculum")}${link("classics", "Classics")}${link("play", "Playground")}${link("exercises", "Exercises")}${link("projects", "Projects")}${external(forum, "Community")}</nav>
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
const studios = [
  ...new Map(
    modules
      .filter((m) => m.guide)
      .map((m) => [m.guide.art, { ...m.guide, title: m.level }]),
  ).values(),
];
const core = modules.filter((m) => !m.guide);
const classicModules = modules.filter((m) => m.guide);
const lessonsOf = (group) => group.flatMap((m) => m.lessons);
const completedIn = (group) =>
  lessonsOf(group).filter((l) => done(l.id)).length;
const cover = (guide) =>
  `<img class="cover" src="assets/editions/${guide.art}.webp" width="1024" height="576" alt="">`;
const artTitle = {
  language: "From <em>scratch</em>",
  geometry: "Classical <em>ML</em>",
  vision: "Neural <em>architectures</em>",
  frontier: "Modern <em>methods</em>",
};
const studioLinks = (selected = "") =>
  `<div class="studios" role="navigation" aria-label="Classic study paths">${studios.map((s, i) => `<a href="#classics/${s.art}" ${selected === s.art ? 'aria-current="page"' : ""}><small>${num(i)}</small> ${s.title}</a>`).join("")}</div>`;

function catalog() {
  const levels = [
    "All modules",
    "Foundations",
    "Applied",
    "Advanced",
    "Classics",
  ];
  const grid = (group) =>
    `<div class="cards ${view}">${group.map((m) => card(modules.indexOf(m))).join("")}</div>`;
  const showCore = filter !== levels.at(-1),
    showStudio = !showCore || filter === levels[0];
  $("#catalog").innerHTML =
    `<div class="row cathead"><div class="catTitle"><h2>Learning path</h2><a class="libraryLink" href="#library">All lessons ${icon("arrow-right", 16)}</a></div><div class="tabs">${levels.map((s) => `<button aria-pressed="${filter === s}" data-level="${s}">${s}</button>`).join("")}</div>
 <div class="switch">${["grid", "list"].map((v) => `<button class="square" aria-pressed="${view === v}" data-view="${v}" aria-label="${v} view">${icon(v === "grid" ? "grid-2x2" : "list", 18)}</button>`).join("")}</div></div>
 ${showCore ? grid(filter === levels[0] ? core : core.filter((m) => m.level === filter)) : ""}
 ${
   showStudio
     ? `<section class="studio-section ${showCore ? "separated" : ""}"><div class="row"><div><div class="kicker">Four study paths</div><h2>Classic <em>experiments</em></h2></div><a href="#classics" class="outline">Study guides ${icon("arrow-right")}</a></div>
 <p>Start with Karpathy’s scalar engine or explore the ideas behind support vectors, image transformers and generative models.</p>
 ${studioLinks()}
 ${grid(classicModules)}</section>`
     : ""
 }`;
}
function home() {
  main.innerHTML = `<section class="hero wrap"><div class="intro"><div class="kicker">Interactive deep learning course</div>
 <h1>PyTorch <em>Atlas</em></h1>
 <p>From your first tensor to a working GPT. Derive a result, test it in Python and debug your models in <a class="libraryLink" href="#library/workshop">${keys.length} workshops</a>.</p>
 <div class="row"><a class="primary" href="#lesson/${resume()}">${state.last ? "Continue learning" : "Start learning"} ${icon("arrow-right")}</a><a class="outline" href="#play">${icon("box", 19)} Open playground</a></div>
 <div class="stats">${icon("layers-3", 17)} ${modules.length} modules <span></span> <a class="libraryLink" href="#library">${icon("book-open", 17)} ${keys.length} lessons</a> <span></span> ${icon("circle-play", 17)} ${Object.keys(films).length} films</div></div>
 <a class="heroart machine" href="#classics"><img src="assets/editions/machine.webp" width="1500" height="844" fetchpriority="high" alt="A paper tape curls into a cutaway neural computer with a loss surface on its screen"><div><small>FEATURE</small> Classic experiments ${icon("arrow-up-right", 15)}</div></a></section>
 <section class="wrap" id="catalog"></section>
 <section class="wrap endblock"><h2>Build with others</h2><p>Bring a learning curve, a broken assumption or a useful experiment to the student community.</p>${external(forum + "/categories/q-a", "Ask a question")} ${external(forum + "/categories/show-and-tell", "Show your work")}</section>`;
  catalog();
}
function classics(id) {
  const track = studios.find((s) => s.art === id) || studios[0];
  const group = classicModules.filter((m) => m.level === track.title);
  const path = lessonsOf(group),
    position = studios.indexOf(track);
  const first = path.find((l) => !done(l.id)) || path[0],
    prior = findLesson(track.prerequisite);
  const n = completedIn(group);
  const next = studios[(position + 1) % studios.length];
  main.innerHTML = `<div class="wrap edition">
  ${studioLinks(track.art)}
  <div class="guide-head"><div><div class="kicker">Classic experiments · Path ${num(position)}</div>
  <h1>${artTitle[track.art]}</h1>
  <p>${esc(track.summary)}</p>
  <div class="row"><a class="primary" href="#lesson/${first.id}">${n === path.length ? "Review path" : n ? "Continue path" : "Start path"} ${icon("arrow-right")}</a><span>${n} / ${path.length} completed</span></div>
  <p class="prereq">Recommended first · <a href="#lesson/${prior.id}">${prior.title} ${icon("arrow-up-right", 14)}</a></p></div>
  <div class="guide-art">${cover(track)}</div></div>
  <div class="guide-content">
  ${group
    .map((m) => {
      const i = modules.indexOf(m);
      return `<section class="guide-unit"><div>
    <div class="row"><small>Module ${num(i)}</small>${mark(moduleKeys[i], m.title)}</div><h2>${esc(m.title)}</h2><p>${m.intro}</p>
    <div class="row unitlinks"><a href="#play/${m.demo}">${icon("box", 16)} ${demos[m.demo][0]}</a><a href="notebooks/${num(i)}.ipynb" download>${icon("download", 16)} Notebook</a></div></div>
    <div class="papers">${m.lessons.map((l, j) => `<div class="paper"><span>${done(l.id) ? icon("circle-check", 17) : num(j)}</span><div><a class="paper-link" href="#lesson/${l.id}">${esc(l.title)}</a>${external(l.ref, esc(l.credit))}</div><small>${l.minutes} min</small></div>`).join("")}</div>
    </section>`;
    })
    .join("")}</div>
  <section class="endblock next-guide">${cover(next)}<div><small>Another path</small><h2><a href="#classics/${next.art}">${next.title} ${icon("arrow-right", 25)}</a></h2><p>${next.summary}</p></div></section>
  <p class="attribution">These short, independent experiments teach selected ideas from the linked work. They use smaller datasets and models. The authors of the original work do not sponsor this course.</p>
  </div>`;
}
function lessonRow(id) {
  const l = findLesson(id);
  return `<a class="lessonrow" href="#lesson/${id}" ${location.hash.split("/").slice(0, 2).join("/") === "#lesson/" + id ? 'aria-current="step"' : ""}>${done(id) ? icon("circle-check") : `<small>${num(l.j)}</small>`}<span>${l.title}</span>${icon("chevron-right", 15)}</a>`;
}
function outline(i) {
  return `<aside><a href="${modules[i].guide ? "#classics/" + modules[i].guide.art : "#home"}" class="back">${icon("arrow-left", 16)} ${modules[i].guide ? modules[i].level : "Curriculum"}</a>
 <small>MODULE ${num(i)} / ${modules.length}</small><h3>${modules[i].title}</h3><progress aria-label="Module progress" value="${count(i)}" max="4"></progress>
 ${modules[i].lessons.map((l) => lessonRow(l.id)).join("")}<div class="other"><label>Jump to module<select id="jump">${modules.map((m, n) => `<option value="${nextIn(n).id}" ${n === i ? "selected" : ""}>${num(n)} · ${m.title}</option>`).join("")}</select></label>
 <a href="#library">${icon("book-open")} All lessons</a><a href="#exercise/${num(i)}">${icon("flask-conical")} Coding exercise</a><a href="#practice/${num(i)}">${icon("circle-check")} Review this module</a><a href="notebooks/${num(i)}.ipynb" download>${icon("download")} Module notebook</a>${external(forum + "/categories/q-a", "Get help")}</div></aside>`;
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
  return `<section class="film"><h3>${title}</h3><video aria-label="${esc(title)}" preload="metadata" controls playsinline><source src="media/${id}.mp4" type='video/mp4; codecs="avc1.64001F"'><source src="media/${id}.webm" type='video/webm; codecs="vp9"'><track default src="media/${id}.vtt" kind="captions" srclang="en" label="English"></video>
 <div class="row filmActions">${listen("Narrated replay")}<label>Voice speed<select class="voiceSpeed"><option value="0.8">0.8×</option><option selected value="1">1×</option><option value="1.2">1.2×</option><option value="1.5">1.5×</option></select></label><a href="media/${id}.mp4" download>${icon("download", 16)} MP4</a></div>
 <p class="nowReading" hidden></p>
 <details><summary>Transcript · 24 seconds</summary>${cues.map((c, i) => `<p><button class="cueTime" data-cue="${i}" aria-label="Jump to ${i * 6} seconds">0:${String(i * 6).padStart(2, "0")}</button> ${esc(c)}</p>`).join("")}
 <p class="voiceNote">Select a time to inspect that scene. Narration uses your browser’s voice. With reduced motion, you’ll see a still from each scene. The downloadable film is silent.</p></details></section>`;
}
function lesson(l) {
  const { i, id } = l,
    m = modules[i],
    n = keys.indexOf(id),
    prev = keys[n - 1],
    next = keys[n + 1];
  state.last = id;
  state.lastSection = "";
  save();
  const isMac = id === "coreml";
  const page = renderChapter(l, { esc, syntax, icon });
  const filename = l.file || id + ".py";
  const direct = m.guide && demos[m.demo][1] === id;
  const order = [0, 1, 2].sort(
    (a, b) => ((a + n * 2 + 1) % 3) - ((b + n * 2 + 1) % 3),
  );
  main.innerHTML = `<div class="wrap lesson">${outline(i)}<article class="reader" data-lesson="${id}">
 <div class="row"><small>${m.level} / Lesson ${num(l.j)} of 04 · ${l.minutes} min</small>${listen()}${mark(id, l.title)}</div>
 <h1>${l.title}</h1>
 ${l.credit ? `<div class="origin">${icon("book-open", 17)}${external(l.ref, esc(l.credit))}</div>` : ""}
 <p class="lead">${esc(l.lead)}</p>
 <a class="workshopLink" href="#lesson/${id}/workshop"><span><small>Workshop · ${esc(m.project)}</small>${esc(l.workshop.title)}</span>${icon("arrow-right", 20)}</a>
 ${page.map || ""}<p>${esc(l.detail)}</p>${page.start || ""}<div id="lessonFigure"></div>
 ${direct ? `<div class="inline-demo"></div>` : `<a class="experiment" href="#play/${m.demo}">${icon("box", 21)} Explore ${esc(demos[m.demo][0])} ${icon("arrow-right")}</a>`}
 ${films[id] ? film(id) : ""}
 ${l.predict ? `<section class="forecast"><h2>Before you run</h2><p>${esc(l.predict)}</p><label>My prediction<input id="prediction" autocomplete="off" placeholder="Write a prediction to compare later" maxlength="1000"></label></section>` : ""}
 ${page.lab}
 <div class="row runlinks">${isMac ? "" : external("https://colab.research.google.com/github/dmoliveira/pytorch-atlas/blob/main/docs/notebooks/" + num(i) + ".ipynb", "Open module in Colab")}<a href="notebooks/${num(i)}.ipynb" download>${icon("download", 16)} Notebook</a></div><details ${n === 0 || l.req ? "open" : ""}><summary>Setup & running instructions</summary>
 <p>${isMac ? "Only the conversion program requires an Apple silicon Mac. You can run the second experiment and the workshop on any supported CPU without coremltools. " : ""}Use Python 3.11–3.13. From a local checkout, create a virtual environment, activate it and install the dependencies once. Alternatively, use the module notebook. This website displays Python and runs the visual experiments in JavaScript.</p>
 <p>Run the original program first. Each assertion tests a specific prediction. If your experiment changes the assumptions, write down which checks should fail and replace those predictions with new ones.</p>
 <pre tabindex="0" aria-label="Setup commands">git clone ${repo}.git
cd pytorch-atlas
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r ${l.req && !isMac ? "extended" : "requirements"}.txt${isMac ? "\npython -m pip install coremltools==9.0" : ""}
python docs/labs/${filename}</pre><p>On Windows use <code>py</code> and activate with <code>.venv\\Scripts\\Activate.ps1</code> in PowerShell. ${external(repo + "#readme", "Full setup")}</p></details>
 <div class="code"><div class="row"><small>${filename}</small><button id="copy">${icon("copy", 15)} Copy</button><a href="labs/${filename}" download>${icon("download", 16)} Download</a></div><pre tabindex="0"><code>${syntax(l.code)}</code></pre></div>
 <details id="example"><summary>Compare with a recorded run</summary><p>Example output from Python 3.13 and PyTorch 2.16 on Apple silicon. Numerical results and timings can vary by system.</p><pre tabindex="0">Loading example…</pre>${id === "plots" ? '<img src="assets/curves.png" alt="Training and validation error fall rapidly. The best validation error occurs at step 68.">' : ""}</details>
 ${l.resolution ? `<details class="resolve"><summary>Compare your prediction</summary><p class="your-guess" hidden></p><p>${esc(l.resolution)}</p></details>` : ""}
 ${page.tour || ""}
 ${["perceptron", "hand_mlp", "nonlinear", "kernel_map"].includes(id) ? '<a class="experiment studyLink" href="#live/train">Live training · Fit a decision boundary →</a>' : ""}
 ${studyFrom(id)}
 ${page.next || ""}
 ${renderRepair(l, { esc, icon })}
 ${renderWorkshop(l, m, { esc, syntax, icon })}
 ${page.apply}
 <h2>Try it yourself</h2><p>${esc(l.exercise)}</p>
 <details><summary>Show worked answer</summary><p>${esc(l.answer)}</p></details>
 ${page.challenge || ""}
 <section class="quiz"><h2>Knowledge check ${state.passed.includes(id) ? icon("circle-check", 23) : ""}</h2><p>${esc(l.question)}</p>
 ${order.map((k, j) => `<button data-answer="${k}"><small>${"ABC"[j]}</small>${esc(l.choices[k])}</button>`).join("")}<div role="status" id="feedback"></div></section>
 <label class="notes">My notes<textarea placeholder="What did you predict? What changed?" rows="4"></textarea></label>
 <small>Saved in this browser · <a href="#progress">Export progress</a></small>
 ${l.j === 3 ? `<a class="experiment" href="#exercise/${num(i)}">${icon("flask-conical", 18)} Coding exercise · ${esc(m.challenge.title)} ${icon("arrow-right", 18)}</a>` : ""}
 <div class="reading">${external(l.ref, l.credit ? "Read the original" : "Further reading")} <a class="reviewLink" href="#practice/${num(i)}">Review this module →</a> ${external(forum + "/categories/show-and-tell", "Share a result")}</div>
 <div class="row finish">${prev ? `<a href="#lesson/${prev}">${icon("arrow-left")} Previous</a>` : ""}<button class="outline" id="done">${icon("check")} ${done(id) ? "Completed" : "Mark complete"}</button><a class="primary" href="${next ? "#lesson/" + next : "#projects"}">${next ? "Next lesson" : "Projects"} ${icon("arrow-right")}</a></div></article></div>`;
  renderFigure($("#lessonFigure"), l, { esc, icon, repo, toast });
  wireOutline(id, (part) => {
    if (!part || state.lastSection === part) return;
    state.lastSection = part;
    save();
  });
  if (direct) mount(m.demo, $(".inline-demo"), null, true);
  const loadResult =
    (path, baseline = false) =>
    async (event) => {
      const panel = event.currentTarget;
      if (!panel.open) return;
      const output = panel.querySelector("pre");
      try {
        const data = await fetch(path).then((r) => r.json());
        output.textContent = data[id] || "Run the lab to see this result.";
        if (baseline && id === "boosting" && !panel.querySelector("figure"))
          panel.insertAdjacentHTML("beforeend", boostingCurve(data[id]));
      } catch {
        output.textContent =
          "Example unavailable. Download and run the lab to check the output.";
      }
    };
  $("#example").ontoggle = loadResult("results.json", true);
  $("#experimentOutput").ontoggle = loadResult("experiment-results.json");
  $("#jump").onchange = (evt) => (location.hash = "lesson/" + evt.target.value);
  const copyCode = (source) => async () => {
    try {
      await navigator.clipboard.writeText(source);
      toast("Python copied");
    } catch {
      toast("Select the code to copy it manually.");
    }
  };
  $("#copy").onclick = copyCode(l.code);
  $("#copyExperiment").onclick = copyCode(l.chapter.experiment.code);
  $("#copyWorkshop").onclick = copyCode(l.workshop.code);
  wireWorkshop(l.workshop, state.investigated.includes(id), () => {
    state.investigated.push(id);
    save();
  });
  if (l.application) {
    $("#copyApplication").onclick = copyCode(l.application.code);
    wireApplication(l.application, state.applied.includes(id), () => {
      state.applied.push(id);
      save();
    });
  }
  wireRepair(l.repair, state.repaired.includes(id), { syntax, esc }, () => {
    state.repaired.push(id);
    save();
  });
  wireCheck(l, esc, state.calculated.includes(id), () => {
    state.calculated.push(id);
    save();
  });
  if (l.predict) {
    const field = $("#prediction");
    field.value = state.predictions[id] || "";
    const showPrediction = () => {
      const preview = $(".your-guess");
      preview.hidden = !field.value;
      preview.textContent = "You predicted “" + field.value + "”";
    };
    showPrediction();
    field.oninput = () => {
      showPrediction();
      if (field.value) state.predictions[id] = field.value;
      else delete state.predictions[id];
      save();
    };
  }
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
    header(m.guide ? "classics" : "home");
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
  wireLessonVoice($(".reader .listen"), listeningGuide(l, order), toast);
  wireFilm(id);
}
function wireFilm(id) {
  if (films[id]) wireNarration($(".film"), films[id][1], toast);
}
const filmMap = {
  merges: "byte_pairs",
  margin: "kernel_map",
  neighbors: "gcn",
  diffusion: "posterior",
};
const groups = [
  [
    "Core course",
    Object.keys(demos).filter((k) => !classicModules.some((m) => m.demo === k)),
  ],
  ...studios.map((s) => [
    s.title,
    classicModules.filter((m) => m.level === s.title).map((m) => m.demo),
  ]),
];
function play(id) {
  if (!Object.hasOwn(demos, id)) id = "descent";

  const filmId = filmMap[id] || id;
  const params = location.hash.split("/")[2]?.split(",").map(Number);
  const selected = groups.findIndex((g) => g[1].includes(id));
  const allIds = groups.flatMap((g) => g[1]),
    idx = allIds.indexOf(id);
  const neighbor = (i, t) => `<a href="#play/${allIds[i]}">${t}</a>`;
  const puzzle = challenges[id];
  main.innerHTML = `<div class="wrap laboratory">
   <div class="labTitle"><div><div class="kicker">Interactive experiments</div><h1>Playground</h1></div>
   <div class="modelShortcuts"><a href="#live/train">Train a network →</a><a href="#live/digits">Draw a digit →</a><a href="#live/language">Try the GPT →</a></div>
   <label>Choose an experiment<select id="labJump">${groups.map(([title, ids]) => `<optgroup label="${title}">${ids.map((k) => `<option ${id === k ? "selected" : ""} value="${k}">${demos[k][0]}</option>`).join("")}</optgroup>`).join("")}</select></label></div>
   <div class="labLinks"><div class="studios" role="navigation" aria-label="Experiment groups">${groups.map(([title, ids], i) => `<a ${selected === i ? 'aria-current="page"' : ""} href="#play/${ids[0]}">${title} <small>${ids.length}</small></a>`).join("")}</div>
   <div class="pills">${groups[selected][1].map((k) => `<a href="#play/${k}" ${id === k ? 'aria-current="page"' : ""}>${demos[k][0]}</a>`).join("")}</div></div>
   <div id="lab"></div>
   <div class="row lab-navigation">${idx ? neighbor(idx - 1, icon("arrow-left", 15) + " Previous") : ""}<button id="copyState">${icon("copy", 16)} Copy experiment link</button>${idx < allIds.length - 1 ? neighbor(idx + 1, "Next " + icon("arrow-right", 15)) : ""}</div>
   ${
     puzzle
       ? `<section class="quiz calc"><h2>Check your calculation ${state.solved.includes(id) ? icon("circle-check", 22) : ""}</h2><p>${puzzle[0]}</p>
    <form class="row"><label>Answer<input type="text" autocapitalize="off" placeholder="Number" required autocomplete="off"></label><button class="primary">Check answer</button></form>
    <div role="status" id="feedback"></div><details><summary>Worked solution</summary><p>${puzzle[2]}</p></details></section>`
       : ""
   }
   ${films[filmId] ? film(filmId) : ""}
   <section class="endblock"><h2>Short films</h2><p>Each film has captions, a transcript and browser narration.</p><div class="row">${Object.entries(
     films,
   )
     .map(
       ([k, [title]]) =>
         `<a href="#lesson/${k}">${icon("circle-play")} ${title}</a>`,
     )
     .join("")}</div></section>
   <div class="all-demos"><img loading="lazy" src="assets/landscape.webp" width="1672" height="941" alt="">
    <div><h2>Explore all ${allIds.length} experiments</h2>
      ${groups.map(([title, ids]) => `<h3>${title}</h3><div>${ids.map((k) => `<a href="#play/${k}">${demos[k][0]} ${state.solved.includes(k) ? icon("circle-check", 14) : ""}</a>`).join("")}</div>`).join("")}
    </div>
   </div>
   </div>`;
  $("#labJump").onchange = (e) => (location.hash = "play/" + e.target.value);
  mount(id, $("#lab"), params);
  wireFilm(filmId);
  $("#copyState").onclick = async () => {
    const values = [...document.querySelectorAll("#lab input")].map(
      (input) => input.value,
    );
    const url = new URL(location.href);
    url.search = "";
    url.hash = "play/" + id + "/" + values.join(",");
    try {
      await navigator.clipboard.writeText(url.href);
      toast("Link copied with slider values");
    } catch {
      window.prompt("Copy this link", url.href);
    }
  };
  if (puzzle)
    $(".calc form").onsubmit = (evt) => {
      evt.preventDefault();
      const raw = $(".calc input")
        .value.trim()
        .replace("−", "-")
        .replace(",", ".");
      const answer = Number(raw);
      if (!raw || !Number.isFinite(answer))
        return ($("#feedback").textContent = "Enter a finite number.");
      const correct = Math.abs(answer - puzzle[1]) < 0.0005;
      $("#feedback").textContent = correct
        ? "Correct. " + puzzle[2]
        : "Try again. Use the settings in the question. Round to at least three decimal places when needed.";
      if (correct && !state.solved.includes(id)) {
        state.solved.push(id);
        save();
        $(".calc h2").insertAdjacentHTML("beforeend", icon("circle-check", 22));
      }
    };
}
function projectPage() {
  main.innerHTML = `<div class="wrap narrow">${head("Eight semester projects", "Projects", "A suggested four-year path. Each semester, extend a lab into an independent investigation and ask a classmate to reproduce it.")}
 <a class="codingEntry" href="#exercises">Try a shorter coding exercise ${icon("arrow-right", 17)}</a>
 <h2>Replay a study</h2><p>Try the controls, inspect the measured results and reproduce the experiment in Python.</p>
 <div class="studyLinks">${studyLinks}</div><h2>Choose a semester</h2>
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
  const priority = [state.last, ...state.saved, ...state.done, ...keys].filter(
    (id) => keys.includes(id),
  );
  const nextCheck = priority.find((id) => !state.calculated.includes(id));
  const nextRepair = priority.find((id) => !state.repaired.includes(id));
  const nextWorkshop = priority.find((id) => !state.investigated.includes(id));
  const problems = lessons.filter((l) => l.application);
  const nextProblem = priority.find(
    (id) => findLesson(id).application && !state.applied.includes(id),
  );
  const ready = queue(state, lessons).length;
  main.innerHTML = `<div class="wrap narrow">${head("Student dashboard", "My progress", storage ? "Progress, review dates, bookmarks, predictions and notes are stored only in this browser. Export a copy before clearing site data or switching devices." : "Storage is unavailable. Export your data before closing this tab.")}
 <div class="summary"><h2>${pct()}% complete</h2><progress aria-label="Course progress" value="${state.done.length}" max="${keys.length}"></progress><p>${state.done.length} of ${keys.length} lessons · ${state.passed.length} checks passed · ${state.solved.length} / ${Object.keys(challenges).length} calculations · ${state.saved.length} bookmarks</p>
 <div class="row"><a class="primary" href="#lesson/${resume()}">Continue ${icon("arrow-right")}</a><a class="outline" href="#practice">Quick review${ready ? " · " + ready + " ready" : ""}</a><button class="outline" id="export">${icon("download")} Export</button><button class="outline" id="import">${icon("upload")} Import</button><input type="file" accept=".json" hidden></div></div>
 <div class="row progressMath"><a href="#lesson/${nextCheck || keys[0]}/worked">${icon("circle-check", 18)} ${nextCheck ? "Next worked example" : "Revisit the examples"} ${icon("arrow-right", 15)}</a><span>${state.calculated.length} / ${keys.length} numerical checks passed</span></div>
 <div class="row progressWorkshops"><a href="#lesson/${nextWorkshop || keys[0]}/workshop">${icon("flask-conical", 18)} ${nextWorkshop ? "Next workshop" : "Revisit the workshops"} ${icon("arrow-right", 15)}</a><span>${state.investigated.length} / ${keys.length} workshop checks passed · <a href="#library/workshop">Browse all</a></span></div>
 ${problems.length ? `<div class="row progressApplications"><a href="#lesson/${nextProblem || problems[0].id}/apply">${icon("flask-conical", 18)} ${nextProblem ? "Next application problem" : "Revisit application problems"} ${icon("arrow-right", 15)}</a><span>${state.applied.length} / ${problems.length} problems solved · <a href="#library/apply">Browse all</a></span></div>` : ""}
 <div class="row progressRepairs"><a href="#lesson/${nextRepair || keys[0]}/debug">${icon("flask-conical", 18)} ${nextRepair ? "Next debugging exercise" : "Revisit the debugging exercises"} ${icon("arrow-right", 15)}</a><span>${state.repaired.length} / ${keys.length} programs repaired · <a href="#library/debug">Browse all</a></span></div>
 <div class="row progressExercises"><a href="#exercises">${icon("flask-conical", 18)} Coding exercises ${icon("arrow-right", 15)}</a><span>${state.coded.length} / ${modules.length} marked complete</span></div>
 <div class="path-progress">${[["Core curriculum", core, "#home"], ...studios.map((s) => [s.title, classicModules.filter((m) => m.level === s.title), "#classics/" + s.art])].map(([title, group, url]) => `<a href="${url}"><span>${title}</span><b>${completedIn(group)} / ${lessonsOf(group).length}</b><progress aria-label="${title}" value="${completedIn(group)}" max="${lessonsOf(group).length}"></progress></a>`).join("")}</div>
 <details class="progress-questions"><summary>Playground calculations <small>${state.solved.length}/${Object.keys(challenges).length}</small></summary><div class="pills">${Object.keys(
   challenges,
 )
   .map(
     (k) =>
       `<a href="#play/${k}">${state.solved.includes(k) ? icon("circle-check", 15) : ""}${demos[k][0]}</a>`,
   )
   .join("")}</div></details><h2>Module progress</h2>
 ${modules.map((m, i) => `<details><summary>${num(i)} · ${m.title} <small>${count(i)}/4</small></summary>${m.lessons.map((l) => lessonRow(l.id)).join("")}</details>`).join("")}
 ${
   Object.keys(state.predictions).length
     ? `<h2>My predictions</h2>${Object.entries(state.predictions)
         .map(
           ([id, t]) =>
             `<h3><a href="#lesson/${id}">${findLesson(id).title}</a></h3><p class="note">${esc(t)}</p>`,
         )
         .join("")}`
     : ""
 }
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
          "Replace your progress, reviews, predictions, notes and bookmarks with this backup?",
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
let findLessons;
function search() {
  findLessons ??= lessonSearch(lessons, modules);
  dialog.innerHTML = `<div class="row finder">${icon("search", 22)}<input type="search" aria-label="Search course" maxlength="160" placeholder="Search concepts, figures, authors…"><button class="square" aria-label="Close">${icon("x")}</button></div><div id="hits"></div>`;
  const input = $("dialog input");
  const update = () => {
    const terms = normalize(input.value).split(" ").filter(Boolean);
    const hit = findLessons(terms);
    const modelLinks = [
      [
        "train",
        "Train a network",
        "live model training classifier spiral moons rings XOR decision boundary",
      ],
      [
        "digits",
        "Draw a digit",
        "live model sketch drawing handwriting CNN LeNet classifier",
      ],
      [
        "language",
        "Inside a small GPT",
        "live model try the GPT generation transformer inspect attention sampling",
      ],
    ]
      .filter(
        ([, name, termsForModel]) =>
          terms.length &&
          terms.every((q) =>
            normalize(name + " " + termsForModel).includes(q),
          ) &&
          /live|draw|sketch|handwriting|inside|sampling|try the gpt|spiral|train a network|moons/.test(
            terms.join(" "),
          ),
      )
      .map(
        ([id, name]) =>
          `<a href="#live/${id}"><small>Live model</small>${name}</a>`,
      )
      .join("");
    const codingLinks = terms.length
      ? modules
          .map((m, i) => {
            const task = m.challenge;
            if (
              !terms.every((q) =>
                normalize(
                  [
                    "coding exercise",
                    task.name,
                    task.title,
                    m.title,
                    num(i),
                  ].join(" "),
                ).includes(q),
              )
            )
              return "";
            return `<a href="#exercise/${num(i)}"><small>Coding exercise ${num(i)}</small>${esc(task.title)}</a>`;
          })
          .join("")
      : "";
    const preferCoding = terms.some((q) => ["exercise", "coding"].includes(q));
    $("#hits").scrollTop = 0;
    $("#hits").innerHTML =
      modelLinks +
        (preferCoding ? codingLinks : "") +
        hit
          .map(({ lesson: l, section }) => {
            const path = section ? "/" + section.part : "";
            const detail = section
              ? `${section.label} · ${esc(section.title)}`
              : esc(l.credit);
            return `<a href="#lesson/${l.id}${path}"><small>${num(l.i)} / ${modules[l.i].title}</small>${esc(l.title)}${terms.length ? `<span class="byline">${detail}</span>` : ""}</a>`;
          })
          .join("") +
        (preferCoding ? "" : codingLinks) ||
      "<p>No lessons found. Try “vision” or “GPU”.</p>";
  };
  update();
  dialog.showModal();
  input.focus();
  input.oninput = update;
  input.onkeydown = (e) => {
    if (e.key === "Enter") $("#hits a")?.click();
    if (e.key === "Escape") {
      e.preventDefault();
      dialog.close();
    }
  };
  dialog.onclick = (e) => {
    if (e.target === dialog || e.target.closest("a,button")) dialog.close();
  };
}
function render() {
  clearTimeout(timeout);
  $("#toast").textContent = "";
  if (dialog.open) dialog.close();
  const [page = "home", id, part, frame] = location.hash.slice(1).split("/");
  const valid = page === "lesson" && findLesson(id);
  if (valid && $(".reader")?.dataset.lesson === id && jumpToSection(part)) {
    if (part === "figure" && frame !== undefined) setFrame(frame);
    return;
  }
  stopSpeech();
  header(
    valid
      ? modules[valid.i].guide
        ? "classics"
        : "home"
      : page === "exercise"
        ? "exercises"
        : page === "live"
          ? "play"
          : page === "study"
            ? "projects"
            : page || "home",
  );
  const coding = {
    modules,
    state,
    esc,
    icon,
    syntax,
    repo,
    external,
    toggle,
    toast,
  };
  const routes = {
    home,
    library: (activity) =>
      library(main, activity, { modules, state, icon, esc, mark }),
    classics,
    study: (id) => study(main, id, esc, repo),
    live: (id) => live(main, id, esc, repo),
    play,
    progress,
    practice: (id) =>
      review(main, id, { state, modules, lessons, esc, syntax, save }),
    saved,
    projects: projectPage,
    exercises: () => exerciseList(main, coding),
    exercise: (id) => exercise(main, id, coding),
  };
  if (valid) lesson(valid);
  else if (Object.hasOwn(routes, page)) routes[page](id);
  else home();
  document.title =
    !page || page === "home"
      ? "PyTorch Atlas — An interactive deep learning course"
      : (page === "play"
          ? demos[Object.hasOwn(demos, id) ? id : "descent"][0] + " · "
          : "") +
        ($("main h1")?.textContent || "Course") +
        " · PyTorch Atlas";
  if (valid && jumpToSection(part)) {
    if (part === "figure" && frame !== undefined) setFrame(frame);
    return;
  }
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
  if (
    el.getAttribute("href") === location.hash &&
    el.closest("a") &&
    !el.classList.contains("skip")
  ) {
    const [, , part, frame] = location.hash.split("/");
    if (!jumpToSection(part)) window.scrollTo(0, 0);
    else if (part === "figure" && frame !== undefined) setFrame(frame);
  }
  if (el.getAttribute("href") === "#home") {
    filter = "All modules";
    if ($("#catalog")) catalog();
  }
});
document.addEventListener("keydown", (e) => {
  if (
    e.target.matches(
      'textarea,input:not([type="checkbox"]):not([type="range"]),select',
    )
  )
    return;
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
