// These outcomes come from Python. The page only selects verified programs.
// No learner input is evaluated here.
export function renderRepair({ repair, id }, { esc, icon }) {
  const order = Math.random() < 0.5 ? [0, 1] : [1, 0];
  const choices = order.map(
    (index, i) => `
    <button type="button" data-patch="${index}" aria-pressed="false">
      <span>${i === 0 ? "A" : "B"}</span>
      <code>${esc(repair.options[index].line)}</code>
    </button>`,
  );
  return `<section class="debugCase" aria-labelledby="chapter-debug">
    <div class="row"><small>Debugging exercise</small>
      <span id="repairPassed" hidden>${icon("circle-check", 18)} <b>Solved</b></span></div>
    <h2 tabindex="-1" id="chapter-debug"><a href="#lesson/${id}/debug">${esc(repair.title)}</a></h2>
    <p>${esc(repair.prompt)}</p>
    <div class="code">
      <div class="row"><small id="variant">Starter</small>
        <button type="button" id="restoreBug">Reset</button>
        <a download="${id}_debug.py" aria-label="Download current Python file">${icon("download", 15)} Download</a></div>
      <pre tabindex="0" aria-label="Current Python example"><code></code></pre>
    </div>
    <dl class="debugValues">
      <div><dt>Observed</dt><dd><code id="observed"></code></dd></div>
      <div><dt>Expected</dt><dd><code>${esc(repair.options[0].output)}</code></dd></div>
    </dl>
    <h3 id="patchPrompt">Which line would you use?</h3>
    <p class="debugHint">Pick a replacement for the highlighted line. Compare results from tested Python runs or download the current file to run it yourself.</p>
    <div role="group" aria-labelledby="patchPrompt" class="patchChoices">${choices.join("")}</div>
    <div class="repairFeedback" role="status" aria-atomic="true"></div>
  </section>`;
}

export function wireRepair(repair, passed, { syntax, esc }, solved) {
  const root = document.querySelector(".debugCase");
  const get = (s) => root.querySelector(s);
  const badge = get("#repairPassed");
  const feedback = get(".repairFeedback");
  const choices = root.querySelectorAll("[data-patch]");
  badge.hidden = !passed;
  function show(index) {
    const option = repair.options[index];
    const lines = repair.code.split("\n");
    if (option) lines[repair.line] = option.line + "  # edit";
    get("a[download]").href =
      "data:text/plain;charset=utf-8," +
      encodeURIComponent(lines.join("\n") + "\n");
    // The last four lines in the file print the comparison shown below.
    get("pre code").innerHTML = lines
      .slice(0, -4)
      .map((line, i) =>
        i === repair.line ? `<mark>${syntax(line)}</mark>` : syntax(line),
      )
      .join("\n");
    get("#variant").textContent = "Starter";
    get("#observed").textContent = option?.output ?? repair.observed;
    choices.forEach((button, i) => {
      const selected = Number(button.dataset.patch) === index;
      button.setAttribute("aria-pressed", String(selected));
      if (selected) get("#variant").textContent = i === 0 ? "Edit A" : "Edit B";
    });
    get("#repairPassed b").textContent =
      index === 0 ? "Solved" : "Solved before";
    if (!option) {
      feedback.textContent = "";
      return;
    }
    const ok = index === 0;
    feedback.dataset.correct = String(ok);
    feedback.innerHTML = `<strong>${ok ? "Matches the target." : "Still different."}</strong> ${esc(option.reason)}`;
    if (ok && badge.hidden) {
      badge.hidden = false;
      solved();
    }
  }
  for (const button of choices)
    button.onclick = () => show(Number(button.dataset.patch));
  get("#restoreBug").onclick = () => show();
  show();
}
