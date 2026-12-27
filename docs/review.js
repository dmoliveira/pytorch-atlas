import { inline } from "./chapters.js";

// Review dates are local calendar days. Moving through a daylight saving
// change must never shorten a day's interval to zero.
export const intervals = [1, 3, 7, 14, 30, 60, 120];
export function localDay(date = new Date()) {
  return Math.floor(
    Date.UTC(date.getFullYear(), date.getMonth(), date.getDate()) / 86400000,
  );
}
export function usesVariant(record) {
  return record?.variant ?? record?.stage % 2 === 1;
}
export function nextReview(prior, correct, day = localDay()) {
  if (correct && prior?.due > day) return prior;
  const stage = correct
    ? Math.min((prior?.stage || 0) + 1, intervals.length)
    : 0;
  const due = correct ? day + intervals[stage - 1] : day;
  const variant = correct ? !usesVariant(prior) : usesVariant(prior);
  // Older backups store only the date and stage. An override is needed when
  // a miss resets the interval or the interval has reached its maximum.
  const record = { stage, due };
  if (usesVariant(record) !== variant) record.variant = variant;
  return record;
}
export function validReviews(rows, keys) {
  return (
    rows === undefined ||
    (rows !== null &&
      typeof rows === "object" &&
      !Array.isArray(rows) &&
      Object.entries(rows).every(
        ([key, r]) =>
          keys.includes(key) &&
          r !== null &&
          typeof r === "object" &&
          (Object.keys(r).length === 2 ||
            (Object.keys(r).length === 3 &&
              Object.hasOwn(r, "variant") &&
              typeof r.variant === "boolean")) &&
          Number.isSafeInteger(r.due) &&
          r.due >= 0 &&
          r.due < 3000000 &&
          Number.isInteger(r.stage) &&
          r.stage >= 0 &&
          r.stage <= intervals.length,
      ))
  );
}
export function queue(state, lessons, day = localDay()) {
  const studied = new Set([
    ...state.passed,
    ...state.done,
    ...Object.keys(state.reviews),
  ]);
  return lessons
    .filter(
      (l) => studied.has(l.id) && (state.reviews[l.id]?.due ?? day) <= day,
    )
    .sort(
      (a, b) =>
        (state.reviews[a.id]?.due ?? day) - (state.reviews[b.id]?.due ?? day),
    );
}
function shuffle(values) {
  const a = values.slice();
  for (let end = a.length - 1; end > 0; end--) {
    const k = Math.floor(Math.random() * (end + 1));
    [a[k], a[end]] = [a[end], a[k]];
  }
  return a;
}
export function bookmarked(state, lessons) {
  return lessons.filter(
    (l) => state.saved.includes(l.id) || state.saved.includes("module-" + l.i),
  );
}
function waitText(record, day) {
  const delay = record.due - day;
  return delay <= 0
    ? "Ready now"
    : delay === 1
      ? "Tomorrow"
      : "In " + delay + " days";
}
export function review(
  root,
  scope,
  { state, modules, lessons, esc, syntax, save },
) {
  const $ = (s) => root.querySelector(s);
  const number = (n) => String(n + 1).padStart(2, "0");
  const jump = () => {
    $("#reviewTitle").focus({ preventScroll: true });
    window.scrollTo(0, 0);
  };
  function chooser(focus = false) {
    const day = localDay();
    const due = queue(state, lessons, day);
    const saved = bookmarked(state, lessons);
    const groups = [
      ["due", "Ready for review", due],
      ["saved", "Bookmarked lessons and modules", saved],
      ["all", "Entire course", lessons],
      ...[...new Set(modules.map((m) => m.level))].map((level) => [
        level.toLowerCase().replaceAll(" ", "-"),
        level,
        lessons.filter((l) => modules[l.i].level === level),
      ]),
      ...modules.map((m, i) => [
        number(i),
        number(i) + " · " + m.title,
        lessons.filter((l) => l.i === i),
      ]),
    ];
    const selected =
      groups.find(([id, , list]) => id === scope && list.length) ||
      (due.length ? groups[0] : groups.find((g) => g[0] === "01"));
    const scheduled = lessons
      .filter((l) => state.reviews[l.id])
      .sort((a, b) => state.reviews[a.id].due - state.reviews[b.id].due);
    root.innerHTML = `<div class="wrap narrow practice">
      <a class="back" href="#progress">← My progress</a><div class="kicker">Spaced practice</div>
      <h1 id="reviewTitle" tabindex="-1">Quick <em>review</em></h1>
      <p class="lead">Answer up to five questions. See why an answer works, then revisit the ones you missed.</p>
      <section class="reviewPicker">
        <label>Choose material<select id="deck">${groups.map(([id, title, list]) => `<option value="${id}" ${!list.length ? "disabled" : ""} ${selected[0] === id ? "selected" : ""}>${esc(title)} (${list.length})</option>`).join("")}</select></label>
        <div class="row"><button class="primary" id="startReview"></button><p id="dueCount">${due.length} ready now · ${scheduled.filter((l) => state.reviews[l.id].due > day).length} scheduled later</p></div>
      </section>
      <h2>When will I see it again?</h2>
      <p>Completing a lesson or passing a check adds it to the review list. Choose any module to practice sooner. Each answer saves immediately. You can leave between questions.</p>
      <div class="intervals" role="group" aria-label="Days until the next review after successive correct answers">${intervals.map((n) => `<span>${n}<small>${n === 1 ? "day" : "days"}</small></span>`).join("")}</div>
      <p>Each lesson has two cases. A correct answer on a due question schedules the other case for the next interval, up to 120 days. A miss puts the same case back in the queue today. Early practice keeps the scheduled date after a correct answer.</p>
      ${scheduled.length ? `<details class="reviewSchedule"><summary>My review dates · ${scheduled.length}</summary>${scheduled.map((l) => `<div><a href="#lesson/${l.id}">${esc(l.title)}</a><b>${waitText(state.reviews[l.id], day)}</b></div>`).join("")}</details>` : ""}
      <p class="reviewHelp">Your review schedule travels with a <a href="#progress">progress backup</a>. No notifications are sent.</p>
    </div>`;
    const group = () => groups.find((g) => g[0] === $("#deck").value);
    const update = () => {
      const current = group();
      scope = current[0];
      const n = Math.min(current[2].length, 5);
      $("#startReview").textContent =
        `Start ${n} ${n === 1 ? "question" : "questions"} →`;
    };
    update();
    $("#deck").onchange = update;
    $("#startReview").onclick = () => {
      const [key, , items] = group();
      round(
        key === "due" ? shuffle(items.slice(0, 5)) : shuffle(items).slice(0, 5),
      );
    };
    if (focus) jump();
  }

  function round(batch) {
    let index = 0;
    const results = [];
    const answer = (lesson) => {
      const choices = shuffle([0, 1, 2]);
      const alternate = usesVariant(state.reviews[lesson.id]);
      const card = alternate ? lesson.review.variant : lesson;
      const hints = alternate ? card.hints : lesson.review.hints;
      root.innerHTML = `<div class="wrap narrow practice">
        <div class="reviewStripe"><small>Question ${index + 1} of ${batch.length}</small><button id="stopReview">End review</button></div>
        <progress value="${index}" max="${batch.length}" aria-label="Questions answered"></progress>
        <div class="kicker">Module ${number(lesson.i)} · ${esc(modules[lesson.i].title)}</div>
        ${alternate ? "" : `<p class="reviewSetup">${inline(lesson.review.setup, esc)}</p>`}
        <h1 id="reviewTitle" tabindex="-1" class="reviewQuestion">${inline(card.question, esc)}</h1>
        <details class="reviewContext"><summary>Read the setup and Python code</summary><p>${esc(lesson.lead)}</p><p>${esc(lesson.detail)}</p>
        <pre tabindex="0"><code>${syntax(lesson.code)}</code></pre></details>
        <div class="quiz reviewChoices">${choices.map((n, i) => `<button data-choice="${n}"><small>${"ABC"[i]}</small><span>${inline(card.choices[n], esc)}</span></button>`).join("")}</div>
        <div id="rationale" role="status"></div>
        <div class="reviewNext"><a href="#lesson/${lesson.id}">Open lesson →</a><button class="primary" id="nextReview" hidden>${index + 1 === batch.length ? "See results" : "Next question"} →</button></div>
      </div>`;
      jump();
      $("#stopReview").onclick = () => chooser(true);
      $("#nextReview").onclick = () => {
        index++;
        if (index < batch.length) answer(batch[index]);
        else finish();
      };
      const buttons = root.querySelectorAll("[data-choice]");
      buttons.forEach(
        (btn) =>
          (btn.onclick = () => {
            if (results.length > index) return;
            const correct = btn.dataset.choice === "0";
            const day = localDay();
            const record = nextReview(state.reviews[lesson.id], correct, day);
            state.reviews[lesson.id] = record;
            if (correct && !state.passed.includes(lesson.id))
              state.passed.push(lesson.id);
            results.push({ lesson, correct });
            save();
            buttons.forEach((el) => {
              el.disabled = true;
              if (el.dataset.choice === "0") el.classList.add("right");
              else if (btn === el) el.classList.add("wrong");
            });
            $("progress").value = index + 1;
            const hint = correct
              ? ""
              : `<p>${inline(hints[Number(btn.dataset.choice) - 1], esc)}</p>`;
            $("#rationale").innerHTML =
              `<strong>${correct ? "Correct" : "Review this one"} · ${inline(card.choices[0], esc)}</strong>${hint}<p>${inline(card.why, esc)}</p><small>Next review · ${waitText(record, day)}</small>`;
            $("#nextReview").hidden = false;
            $("#nextReview").focus({ preventScroll: true });
          }),
      );
    };
    const finish = () => {
      const missed = results.filter((r) => !r.correct).map((r) => r.lesson);
      root.innerHTML = `<div class="wrap narrow practice">
      <div class="kicker">Review complete</div>
      <h1 id="reviewTitle" tabindex="-1">${results.length - missed.length} of ${results.length} correct</h1>
      <p class="lead">${missed.length ? "Try the missed questions again or revisit their lessons." : "All answers were correct. Your review dates are below."}</p>
      <div class="reviewSchedule">${results.map(({ lesson: l, correct }) => `<div><a href="#lesson/${l.id}">${esc(l.title)}</a><b>${correct ? waitText(state.reviews[l.id], localDay()) : "Try again"}</b></div>`).join("")}</div>
      <div class="row">${missed.length ? '<button class="primary" id="retryReview">Retry missed questions</button>' : ""}<button class="outline" id="chooseAgain">Choose another set</button><a href="#progress">My progress →</a></div>
      </div>`;
      if (missed.length)
        $("#retryReview").onclick = () => round(shuffle(missed));
      $("#chooseAgain").onclick = () => chooser(true);
      jump();
    };
    answer(batch[0]);
  }
  chooser();
}
