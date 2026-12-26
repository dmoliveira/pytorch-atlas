// Recorded studies. Changing a control selects a measured checkpoint or input.
// Inference and training remain reproducible in the linked Python programs.
const labs = {
  digits: {
    name: "One pixel to the right",
    script: "digit_robustness",
    art: "vision",
    back: "lenet",
    file: "digit-study",
    intro:
      "How much does a one-pixel translation cost a digit classifier? Compare two training methods on the same 450 images, across three paired seeds.",
  },
  language: {
    name: "A GPT for animal calls",
    script: "character_gpt",
    art: "language",
    back: "tiny_gpt",
    file: "character-study",
    intro:
      "A small character decoder has seen red animals and it has seen owls. Can it complete a sentence about a red owl when that pairing never appeared in training?",
  },
};
export const studyLinks = Object.entries(labs)
  .map(
    ([key, m]) =>
      `<a href="#study/${key}"><img loading="lazy" src="assets/editions/${m.art}.webp" class="cover" width="1024" height="576" alt=""><span>${m.name} →</span></a>`,
  )
  .join("");
export function studyFrom(id) {
  const entry = Object.entries(labs).find(([, m]) => m.back === id);
  return entry
    ? `<a class="experiment studyLink" href="#live/${entry[0]}">Live model · ${entry[0] === "digits" ? "Draw a digit" : "Try your own prompt"} →</a><a class="experiment studyLink" href="#study/${entry[0]}">Full experiment · ${entry[1].name} →</a>`
    : "";
}
const pct = (p) => (100 * p).toFixed(1) + "%";
const avg = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const option = (key, label) => `<option value="${key}">${label}</option>`;
const col = ["#214f9c", "#bc3816"];

export function curve(points, baseline = null, chosen = -1) {
  const x0 = points[0].step,
    x1 = points.at(-1).step;
  const top =
    1.1 *
    Math.max(...points.flatMap((t) => [t.train, t.validation]), baseline || 0);
  const X = (t) => 69 + (537 * (t - x0)) / (x1 - x0);
  const Y = (v) => 240 - (190 * v) / top;
  const f = (n) => +n.toPrecision(3);
  const series = (key, color) =>
    `<polyline fill="none" stroke="${color}" stroke-width="3.2" points="${points.map((d) => [X(d.step), Y(d[key])].join(",")).join(" ")}"/>${points.map((d) => `<circle cx="${X(d.step)}" cy="${Y(d[key])}" r="${key === "validation" ? 4 : 3}" fill="${color}"/>`).join("")}`;
  return `<svg class="curve" viewBox="0 0 645 295" role="img" aria-label="Training and validation error. Exact values in the adjacent data table.">
   ${[0, 0.25, 0.5, 0.75, 1].map((d) => `<path d="M69 ${Y(d * top)}H606" stroke="#d6dad6"/><text x="58" y="${Y(d * top) + 5}" text-anchor="end">${f(d * top)}</text>`).join("")}
   ${[0, 0.25, 0.5, 0.75, 1].map((d) => `<text x="${X(x0 + d * (x1 - x0))}" y="265" text-anchor="middle">${x0 + d * (x1 - x0)}</text>`).join("")}
   ${baseline === null ? "" : `<path d="M69 ${Y(baseline)}H606" stroke="#14664f" stroke-width="2.4" stroke-dasharray="7 5"/><text fill="#14664f" x="598" y="${Y(baseline) - 10}" text-anchor="end">Bigram ${baseline.toFixed(3)}</text>`}
   <text x="70" y="29" fill="${col[0]}">Training</text><text x="210" y="29" fill="${col[1]}">Validation</text>
   ${series("train", col[0])}${series("validation", col[1])}
   ${chosen >= 0 ? `<path stroke="#222" stroke-dasharray="4 4" d="M${X(points[chosen].step)} 49 V240"/><circle cx="${X(points[chosen].step)}" cy="${Y(points[chosen].validation)}" r="9" stroke="#222" fill="none" stroke-width="2"/>` : ""}
 </svg>`;
}
export function curveTable(points, steps = "Step") {
  return `<details><summary>All recorded values</summary><table><thead><tr><th>${steps}</th><th>Train</th><th>Validation</th></tr></thead><tbody>${points.map((p) => `<tr><td>${p.step}</td><td>${p.train}</td><td>${p.validation}</td></tr>`).join("")}</tbody></table></details>`;
}
export function boostingCurve(text) {
  const points = [
    ...text.matchAll(/(\d+) trees\s+train ([\d.]+)\s+validation ([\d.]+)/g),
  ].map(([, step, t, v]) => ({ step: +step, train: +t, validation: +v }));
  if (points.length < 2) return "";
  return `<figure class="studyFrame"><figcaption>Mean squared error by tree count</figcaption>${curve(points)}${curveTable(points, "Trees")}<p>Compare 20 and 80 trees. Training error falls again, but the validation curve has turned upward.</p></figure>`;
}
function language(root, report, esc) {
  const { history, completions, training, validation, bigram, parameters } =
    report;
  const total = completions.filter((s) => s.generated === s.target).length;
  const $ = (s) => root.querySelector(s);
  root.innerHTML = `<h2>What the model saw</h2>
 <p>Cross six locations with six colors and six animals. Reserve one color per animal at every location. Train on ${training} lines and monitor the other ${validation}. The sentence template is fixed. The task tests whether the model can associate an animal with its call in a new combination.</p>
 <p>The baseline remembers only the previous character. A two-block transformer with ${parameters.toLocaleString("en-US")} trainable parameters sees the entire prefix. Both models are scored on the same next characters, including the end of each line.</p>
 <h2>Replay training</h2>
 <p>Move through the recorded updates. The lines connect sampled checkpoints. The text is the model’s greedy continuation for one fixed prompt.</p>
 <div class="studyFrame"><div id="lossChart"></div>
 <label>Training step <b id="checkpoint"></b><input type="range" min="0" max="${history.length - 1}" step="1" value="1" aria-label="Training checkpoint"></label>
 <div id="stepReadout" role="status"></div>
 <p class="sentence"><span>${esc(completions[0].prompt)}</span><b id="completion"></b></p>
 ${curveTable(history)}</div>
 <p>The vertical axis shows negative log likelihood in nats per character. At step ${history.at(-1).step}, the validation loss is ${history.at(-1).validation} against ${bigram} for the smoothed bigram model. Both use natural logarithms. Lower is better.</p>
 <h2>Try a held-out pairing</h2>
 <p>The validation loss scores every character with the correct prefix. For the task below, the model must use its own previous predictions. A misplaced space or an extra letter spoils an exact match.</p>
 <div class="studyFrame"><label>Prompt<select id="prompt">${completions.map((s, i) => option(i, esc(s.prompt))).join("")}</select></label>
 <div id="generated" aria-live="polite"></div><p>Exact matches · <strong>${total} / ${validation}</strong></p>
 <details><summary>Review every completion</summary><ol>${completions.map((s) => `<li>${esc(s.prompt)}<strong>${esc(s.generated || "∅")}</strong> · ${s.generated === s.target ? "match" : "expected " + esc(s.target)}</li>`).join("")}</ol></details>
 </div>
 <h2>What could fool this test?</h2><p>Every sentence shares a grammar, and some colors occur at the same character offsets. The model can exploit both facts. Swap the withheld colors, vary the prefix length and run new seeds. Pick a fresh final test split after tuning. This small problem cannot establish broad language ability.</p>
 <p>Inspired by <a href="https://karpathy.ai/zero-to-hero.html">Andrej Karpathy’s lectures</a> and <a href="https://arxiv.org/abs/1706.03762">Vaswani and colleagues</a>. The corpus is generated from original templates in the script.</p>`;
  const slider = $('input[type="range"]');
  slider.oninput = () => {
    const n = +slider.value,
      row = history[n];
    $("#lossChart").innerHTML = curve(history, bigram, n);
    $("#checkpoint").textContent = row.step;
    slider.setAttribute("aria-valuetext", row.step + " updates");
    $("#stepReadout").textContent =
      "Train " +
      row.train +
      " · validation " +
      row.validation +
      " nats / character";
    $("#completion").textContent = row.sample || "∅";
  };
  slider.oninput();
  $("#prompt").onchange = () => {
    const { prompt, target, generated } = completions[+$("#prompt").value];
    $("#generated").innerHTML =
      `<p class="sentence">${esc(prompt)}<b>${esc(generated || "∅")}</b></p><p>Target · ${esc(target)} <strong>${generated === target ? "✓ Match" : "Miss"}</strong></p>`;
  };
  $("#prompt").onchange();
}

function digits(root, report) {
  const { test_size, offsets, rows, images, labels } = report;
  const $ = (s) => root.querySelector(s);
  const method = (row) => (row.augmented ? "Augmented" : "Original");
  const seeds = rows.filter((r) => !r.augmented).map((r) => r.seed);
  const directions = ["One left", "Clean", "One right"];
  const rates = (k, augmented) =>
    rows
      .filter((r) => r.augmented === augmented)
      .map((r) => r.correct[k] / test_size);
  const total = (k, augmented) => pct(avg(rates(k, augmented)));
  const heads = directions.map((h) => `<th>${h}</th>`).join("");
  root.innerHTML = `<h2>Change one thing</h2>
 <p>For each seed, train the same two-stage convolutional network for ten epochs. One run sees the original images. In the other, each training image moves left, stays put or moves right with equal probability. A separate random generator keeps the minibatch order and starting weights identical within each pair.</p>
 <div class="studyFrame">
 <h3>Accuracy by input</h3>
 <p>Mean over three seeds on one fixed split · ${test_size} digits per run</p>
 <div class="bars">${directions.map((d, k) => `<section><h4>${d}</h4>${[false, true].map((aug, i) => `<div><span>${aug ? "Augmented" : "Original"}</span><div class="rail"><i style="width:${total(k, aug)};background:${col[i]}"></i></div><b>${total(k, aug)}</b></div>`).join("")}</section>`).join("")}</div>
 <details><summary>All six runs</summary><table><thead><tr><th>Seed</th><th>Training</th>${heads}</tr></thead><tbody>
 ${rows.map((r) => `<tr><td>${r.seed}</td><td>${method(r)}</td>${r.correct.map((n) => `<td>${pct(n / test_size)}</td>`).join("")}</tr>`).join("")}</tbody></table></details>
 </div>
 <p>Right-shift accuracy rose from ${total(2, false)} to ${total(2, true)}. Clean accuracy changed from ${total(1, false)} to ${total(1, true)}. The six runs share the same test rows. Differences across seeds measure optimization variability on this split, not variability across new populations.</p>
 <h2>Inspect a prediction</h2>
 <p>These are the first twelve test images in split order. Choose a seed, then slide the digit by one column. Pixels outside the frame disappear. New pixels are black. Each prediction comes from the recorded run.</p>
 <div class="studyFrame digitStudy">
 <div class="row"><label>Sample<select id="sample">${labels.map((digit, i) => option(i, "#" + (i + 1) + " · Digit " + digit)).join("")}</select></label>
 <label>Seed<select id="seed">${seeds.map((n) => option(n, n)).join("")}</select></label></div>
 <div class="digitLayout"><div id="pixelgrid"></div><div><label>Shift <b id="direction"></b><input type="range" aria-label="Image offset" min="-1" max="1" step="1" value="1"></label>
 <div role="status" id="preds"></div></div></div></div>
 <h2>Run a stricter test</h2>
 <p>The original right-shift failure motivated this intervention. We used the same test images to explore it, so this is an exploratory comparison. Lock the training recipe, define a new split before comparing the approaches and test vertical shifts separately. A change that helps one disturbance can still hurt another.</p>
 <p class="credit">Images from E. Alpaydin and C. Kaynak, <a href="https://doi.org/10.24432/C50P49">Optical Recognition of Handwritten Digits</a> (1998), UCI Machine Learning Repository, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. A subset of scikit-learn’s 8 × 8 images is reproduced with grayscale rendering and optional horizontal shifts.</p>`;
  function update() {
    const i = +$("#sample").value,
      dx = +$("input").value,
      k = offsets.indexOf(dx);
    const seed = +$("#seed").value;
    $("#direction").textContent = directions[k];
    $("input").setAttribute("aria-valuetext", directions[k]);
    const cells = images[i]
      .map((row, y) =>
        row
          .map((_, x) => {
            const pixel = row[x - dx] || 0;
            return `<rect x="${x}" y="${y}" width="1" height="1" fill="rgb(${Array(
              3,
            )
              .fill(Math.round((255 * pixel) / 16))
              .join(",")})"/>`;
          })
          .join(""),
      )
      .join("");
    $("#pixelgrid").innerHTML =
      `<svg role="img" aria-label="Digit ${labels[i]}, ${directions[k]}" viewBox="0 0 8 8" shape-rendering="crispEdges">${cells}</svg>`;
    $("#preds").innerHTML =
      `<p>True label <b>${labels[i]}</b></p>` +
      rows
        .filter((r) => r.seed === seed)
        .map((r) => {
          const pred = r.predictions[k][i];
          return `<p>${method(r)} <b>${pred} · ${pred === labels[i] ? "correct" : "miss"}</b></p>`;
        })
        .join("");
  }
  root.querySelectorAll("select,input").forEach((el) => (el.oninput = update));
  update();
}
export async function study(root, id, esc, repo) {
  const item = labs[id] ?? labs.language;
  if (!Object.hasOwn(labs, id)) return study(root, "language", esc, repo);
  root.innerHTML = `<div class="wrap narrow study">
 <a class="back" href="#projects">← Projects</a>
 <div class="kicker">Recorded experiment</div><h1>${item.name}</h1><p class="lead">${item.intro}</p>
 <a class="experiment" href="#live/${id}">Try the trained model · ${id === "digits" ? "Draw your own digit" : "Write your own prompt"} →</a><div id="replay">Loading results…</div><h2>Reproduce the study</h2>
 <p>Use the <a href="${repo}#readme">course environment</a> and run the command from the repository root. The JSON option creates a new report. Use a fresh filename for each run.</p>
 <pre tabindex="0">python examples/${item.script}.py --report runs/${item.file}.json</pre>
 <div class="row"><a class="primary" href="${repo}/blob/main/examples/${item.script}.py">Python source ↗</a><a class="outline" href="${item.file}.json" download>Download results</a><a href="#lesson/${item.back}">Companion lesson →</a></div>
 <a class="experiment" href="#study/${id === "digits" ? "language" : "digits"}">Next study · ${id === "digits" ? labs.language.name : labs.digits.name} →</a></div>`;
  const el = root.querySelector("#replay");
  try {
    const response = await fetch(item.file + ".json");
    if (!response.ok) throw Error("Report unavailable");
    const data = await response.json();
    if (el.isConnected) (id === "digits" ? digits : language)(el, data, esc);
  } catch {
    el.textContent =
      "The recorded results could not load. Download the report or run the Python example below.";
  }
}
