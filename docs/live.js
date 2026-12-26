import { train } from "./train.js";
import {
  loadModel,
  classify,
  shiftPixels,
  decoder,
  nextProbabilities,
  drawToken,
} from "./inference.js";

const liveModels = {
  digits: {
    title: "Draw a",
    emphasis: "digit",
    lesson: "lenet",
    script: "digit_robustness",
    data: "digit-study",
    intro:
      "Compare two convolutional networks on your own handwriting. Move the ink one pixel and compare the class scores.",
  },
  language: {
    title: "Inside a",
    emphasis: "small GPT",
    lesson: "tiny_gpt",
    script: "character_gpt",
    data: "character-study",
    intro:
      "Write a prompt, inspect the next character and follow attention through two transformer blocks. This model trained on 180 short lines about animals.",
  },
};
const option = (value, title) => `<option value="${value}">${title}</option>`;
const pct = (p) =>
  p > 0 && p < 0.0005 ? "<0.05%" : (p * 100).toFixed(1) + "%";
const argmax = (p) => p.indexOf(Math.max(...p));
const range = (id, label, min, max, start, step = 1) =>
  `<label class="scale" for="${id}"><span>${label} <b id="${id}Value"></b></span><input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${start}"></label>`;
const output = (id, value, $) => {
  $("#" + id + "Value").textContent = value;
  $("#" + id).setAttribute("aria-valuetext", value);
};
const digitsCredit = `Digit samples adapted from E. Alpaydin and C. Kaynak, <a href="https://doi.org/10.24432/C50P49">Optical Recognition of Handwritten Digits</a> (1998), UCI Machine Learning Repository, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Images are rescaled to 0–1 and may be shifted or edited. Compare with <a href="https://cs.stanford.edu/people/karpathy/convnetjs/">Karpathy’s ConvNetJS demos</a>.`;

export async function live(root, id, esc, repo) {
  if (id !== "train" && !Object.hasOwn(liveModels, id)) id = "digits";
  const tabs = `<div class="liveTabs"><a href="#play">← Playground</a><div role="navigation" aria-label="Live models">
    ${[
      ["train", "Train a network"],
      ["digits", "Digit reader"],
      ["language", "Character GPT"],
    ]
      .map(
        ([key, label]) =>
          `<a href="#live/${key}" ${id === key ? 'aria-current="page"' : ""}>${label}</a>`,
      )
      .join("")}</div></div>`;
  if (id === "train") return train(root, tabs, repo);
  const info = liveModels[id];
  root.innerHTML = `<div class="wrap live">${tabs}
    <div class="liveHeading"><div><div class="kicker">Live inference · ${id === "digits" ? "LeNet-style CNN" : "Causal decoder"}</div>
    <h1>${info.title} <em>${info.emphasis}</em></h1></div><p>${info.intro}</p></div>
    <div id="machine"><p role="status">Loading local weights…</p></div>
    <div class="liveNotes"><h2>How to reproduce it</h2>
    <p>PyTorch trained these models on a CPU. This page downloads the weights and evaluates each input in your browser. The course does not send your inputs to a server or save them in progress backups.</p>
    <div class="row"><a href="${repo}/blob/main/LIVE.md">Worked comparisons ↗</a><a href="#lesson/${info.lesson}">Read the lesson →</a><a href="#study/${id}">Inspect the study →</a><a href="${repo}/blob/main/examples/${info.script}.py">Training in Python ↗</a><a href="${repo}/blob/main/docs/inference.js">Inference in JavaScript ↗</a></div>
    <p class="liveCredit">${id === "digits" ? digitsCredit : 'This small character model uses an invented grammar. See <a href="https://karpathy.ai/zero-to-hero.html">Andrej Karpathy’s lectures</a> and <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a> for the ideas behind the experiment.'}</p></div></div>`;
  const target = root.querySelector("#machine");
  try {
    const [model, study] = await Promise.all([
      loadModel(id),
      fetch(info.data + ".json").then((r) => r.json()),
    ]);
    if (!target.isConnected) return;
    if (id === "digits") digitReader(target, model, study);
    else characterReader(target, model, study, esc);
  } catch (e) {
    target.innerHTML = `<p role="alert">The model could not load. Reload this page or <a href="#study/${id}">open the recorded experiment</a>.</p>`;
    console.error(e);
  }
}

function digitReader(root, model, study) {
  const $ = (s) => root.querySelector(s);
  const seeds = [...new Set(study.rows.map((r) => r.seed))];
  const names = ["Original", "Augmented"];
  root.innerHTML = `<div class="bench benchDigits">
   <section class="workpad">
    <div class="benchTitle"><h2>Input</h2><small>8 × 8 pixels</small></div>
    <label>Start from<select id="sourceDigit"><option value="-1">My drawing</option>${study.labels.map((label, i) => option(i, "Sample " + (i + 1) + " · Digit " + label)).join("")}</select></label>
    <div class="pixelPad" role="group" aria-label="Digit drawing pad" aria-describedby="drawHelp">${Array.from({ length: 64 }, (_, i) => `<button type="button" data-pixel="${i}" tabindex="${i === 0 ? 0 : -1}"></button>`).join("")}</div>
    <div class="padButtons"><button id="erase" aria-pressed="false">Erase</button><button id="undoDrawing">Undo</button><button id="clearDrawing">Clear</button></div>
    <p id="drawHelp" class="hint">Drag to draw. Or use arrow keys and Space to change a pixel.</p>
   </section>
   <section class="classification">
    <div class="benchTitle"><h2>Predictions</h2><label class="along">Seed<select id="modelSeed">${seeds.map((s) => option(s, s)).join("")}</select></label></div>
    <div class="predictions" role="status" aria-atomic="true"></div>
    <div class="distribution" aria-label="Class probabilities" role="group"></div>
    <details class="scoreTable"><summary>All class scores</summary><table><thead><tr><th>Digit</th><th>Original</th><th>Augmented</th></tr></thead><tbody id="digitScores"></tbody></table></details>
    <div class="translate">
     ${range("moveX", "Horizontal shift", -3, 3, 0)}${range("moveY", "Vertical shift", -3, 3, 0)}
     <button id="centerInk">Center</button>
    </div>
    <p class="hint">Only the augmented network saw random horizontal shifts during training. Both must choose a digit, even for a blank input. The percentages are softmax scores.</p>
   </section>
  </div>
  <section class="inside"><div class="kicker">Inside the network</div><h2>What does each filter see?</h2>
  <p>Each sheet is a channel after convolution and tanh. Compare the same channel before and after editing the drawing. The two models learned their own filters, so channel numbers need not have matching meanings.</p>
  <div class="bench features"><div>
    <div class="filterChoices"><label>Inspect<select id="whichNet">${names.map((name, i) => option(i, name)).join("")}</select></label>
    <label>Layer<select id="whichLayer"><option value="1">First · 6 channels</option><option value="2">Second · 16 channels</option></select></label></div>
    <canvas id="sheets" width="1024" height="544" role="img" aria-label="Stack of feature maps. The outlined channel is enlarged alongside."></canvas>
    <div class="sheetControls">${range("channel", "Channel", 1, 6, 1)}${range("angle", "View angle", -52, 52, -27)}</div>
  </div><div class="mapInspect"><h3>Selected channel</h3><div id="featureMap"></div><div class="heatLegend"><span>−1</span><i></i><span>+1</span></div>
    <p class="hint" id="featureInfo"></p><details><summary>Read the values</summary><pre tabindex="0" id="featureValues"></pre></details></div></div>
   <details class="deeper"><summary>Experiment · Can you make the models disagree?</summary>
    <p>Choose sample 2 and seed 17. Move the image right by one pixel. Which digit gains probability in the original network? Change only the seed and repeat. Now try a vertical shift. Explain why the training procedure gives no guarantee for that direction.</p>
    <p>Both stages use a 3 × 3 kernel and one pixel of zero padding, then tanh and 2 × 2 average pooling. After the second pool there are 16 × 2 × 2 numbers. A 32-unit hidden layer feeds ten class scores.</p></details>
  </section>`;
  const pad = $(".pixelPad");
  const cells = [...pad.children];
  let pixels,
    previous = [],
    active,
    models;
  const offsets = () => [+$("#moveX").value, +$("#moveY").value];
  function resetPosition() {
    $("#moveX").value = $("#moveY").value = 0;
  }
  function snapshot() {
    previous.push({
      pixels: pixels.slice(),
      sample: $("#sourceDigit").value,
      offset: offsets(),
    });
    if (previous.length > 64) previous.shift();
  }
  function start() {
    const sample = +$("#sourceDigit").value;
    pixels =
      sample < 0
        ? new Float64Array(64)
        : Float64Array.from(study.images[sample].flat(), (v) => v / 16);
    previous = [];
    resetPosition();
    update();
  }
  function update() {
    const [dx, dy] = offsets();
    const input = shiftPixels(pixels, dx, dy);
    const seed = $("#modelSeed").value;
    models = ["original", "augmented"].map((method) =>
      classify(model, seed + "." + method, input),
    );
    for (let i = 0; i < 64; i++) {
      const v = input[i];
      cells[i].style.setProperty("--ink", v);
      cells[i].setAttribute(
        "aria-label",
        `Row ${1 + (i >> 3)}, column ${1 + (i % 8)}, ink ${Math.round(v * 100)}%`,
      );
    }
    $("#undoDrawing").disabled = !previous.length;
    output(
      "moveX",
      dx === 0 ? "0" : Math.abs(dx) + (dx < 0 ? " left" : " right"),
      $,
    );
    output(
      "moveY",
      dy === 0 ? "0" : Math.abs(dy) + (dy < 0 ? " up" : " down"),
      $,
    );
    $(".predictions").innerHTML = models
      .map(({ p }, i) => {
        const top = argmax(p);
        return `<div><div><small>${names[i]}</small><strong>${pct(p[top])}</strong></div><b>${top}</b></div>`;
      })
      .join("");
    $(".distribution").innerHTML = Array.from(
      { length: 10 },
      (_, i) =>
        `<div class="bin">${models.map(({ p }, j) => `<div role="img" aria-label="${names[j]}, digit ${i}, ${pct(p[i])}" title="${names[j]} · ${pct(p[i])}"><i style="height:${100 * p[i]}%"></i></div>`).join("")}<span>${i}</span></div>`,
    ).join("");
    if ($(".classification .scoreTable").open) digitTable();
    inspect();
  }
  function digitTable() {
    $("#digitScores").innerHTML = Array.from(
      { length: 10 },
      (_, i) =>
        `<tr><th scope="row">${i}</th>${models.map(({ p }) => `<td>${(p[i] * 100).toFixed(4)}%</td>`).join("")}</tr>`,
    ).join("");
  }
  $(".classification .scoreTable").ontoggle = digitTable;
  $("#modelSeed").onchange = $("#moveX").oninput = $("#moveY").oninput = update;
  $("#sourceDigit").onchange = start;
  $("#centerInk").onclick = () => {
    resetPosition();
    update();
  };
  $("#erase").onclick = (e) => {
    const el = e.currentTarget;
    el.setAttribute("aria-pressed", el.getAttribute("aria-pressed") !== "true");
  };
  $("#undoDrawing").onclick = () => {
    const item = previous.pop();
    if (!item) return;
    pixels = item.pixels;
    $("#sourceDigit").value = item.sample;
    $("#moveX").value = item.offset[0];
    $("#moveY").value = item.offset[1];
    update();
  };
  function beginEdit() {
    snapshot();
    pixels = shiftPixels(pixels, ...offsets());
    $("#sourceDigit").value = -1;
    resetPosition();
  }
  $("#clearDrawing").onclick = () => {
    beginEdit();
    pixels.fill(0);
    update();
  };
  function focus(i) {
    for (const c of cells) c.tabIndex = -1;
    cells[i].tabIndex = 0;
    cells[i].focus({ preventScroll: true });
  }
  function point(e) {
    const corner = cells[0].getBoundingClientRect();
    const end = cells[63].getBoundingClientRect();
    const x = Math.floor(
      ((e.clientX - corner.left + 1) * 7) / (end.left - corner.left),
    );
    const y = Math.floor(
      ((e.clientY - corner.top + 1) * 7) / (end.top - corner.top),
    );
    return x < 0 || x >= 8 || y < 0 || y >= 8 ? null : [x, y];
  }
  function paint(e) {
    if (!active || active.id !== e.pointerId) return;
    const xy = point(e);
    if (!xy) return;
    const [x, y] = xy,
      [a, b] = active.xy;
    const steps = Math.max(1, Math.abs(x - a), Math.abs(y - b));
    for (let k = 1; k <= steps; k++)
      pixels[
        8 * Math.round(b + ((y - b) * k) / steps) +
          Math.round(a + ((x - a) * k) / steps)
      ] = active.ink;
    active.xy = xy;
    update();
  }
  pad.onpointerdown = (e) => {
    if (e.button !== 0 || active) return;
    const xy = point(e);
    if (!xy) return;
    e.preventDefault();
    pad.setPointerCapture(e.pointerId);
    beginEdit();
    active = {
      xy,
      id: e.pointerId,
      ink: $("#erase").getAttribute("aria-pressed") === "true" ? 0 : 1,
    };
    focus(8 * xy[1] + xy[0]);
    paint(e);
  };
  pad.onpointermove = paint;
  pad.onlostpointercapture =
    pad.onpointerup =
    pad.onpointercancel =
      (e) => {
        if (active?.id === e.pointerId) active = null;
      };
  pad.onclick = (e) => {
    if (e.detail !== 0 || !e.target.matches("button")) return;
    beginEdit();
    const i = +e.target.dataset.pixel;
    pixels[i] =
      pixels[i] || $("#erase").getAttribute("aria-pressed") === "true" ? 0 : 1;
    update();
  };
  pad.onkeydown = (e) => {
    const i = +e.target.dataset.pixel;
    const move = {
      ArrowLeft: i % 8 ? -1 : 0,
      ArrowRight: i % 8 === 7 ? 0 : 1,
      ArrowUp: i >= 8 ? -8 : 0,
      ArrowDown: i < 56 ? 8 : 0,
    };
    if (Object.hasOwn(move, e.key)) {
      e.preventDefault();
      focus(i + move[e.key]);
    }
  };
  function inspect() {
    const first = $("#whichLayer").value === "1";
    const side = first ? 8 : 4;
    const maps = models[+$("#whichNet").value][first ? "first" : "second"].maps;
    const n = maps.length / (side * side);
    $("#channel").max = n;
    const index = +$("#channel").value - 1;
    const selected = maps.subarray(
      index * side * side,
      (index + 1) * side * side,
    );
    const angle = +$("#angle").value;
    output("channel", index + 1 + " of " + n, $);
    output("angle", angle + "°", $);
    drawStack($("#sheets"), maps, side, index, angle);
    $("#featureMap").style.gridTemplateColumns = "repeat(" + side + ",1fr)";
    $("#featureMap").innerHTML = Array.from(
      selected,
      (v) => `<i title="${v.toFixed(4)}" style="background:${tone(v)}"></i>`,
    ).join("");
    $("#featureInfo").textContent =
      `${side} × ${side} activations. Range ${Math.min(...selected).toFixed(3)} to ${Math.max(...selected).toFixed(3)}. Blue is negative, orange positive.`;
    $("#featureValues").textContent = Array.from({ length: side }, (_, i) =>
      Array.from(selected.slice(i * side, (i + 1) * side), (x) =>
        x.toFixed(3).padStart(6),
      ).join(" "),
    ).join("\n");
  }
  $("#channel").oninput =
    $("#angle").oninput =
    $("#whichNet").onchange =
      inspect;
  $("#whichLayer").onchange = () => {
    $("#channel").value = 1;
    inspect();
  };
  $("#sourceDigit").value = 1;
  start();
}

function tone(value) {
  const paint = value >= 0 ? [222, 65, 13] : [22, 67, 170];
  return (
    "rgb(" +
    [250, 248, 239]
      .map((v, i) =>
        Math.round(v + (paint[i] - v) * Math.min(1, Math.abs(value))),
      )
      .join(",") +
    ")"
  );
}

// Orthographic projection of parallel channel planes. Transform all corners,
// then fit a single world-to-screen scale. Paint distant channels first.
function drawStack(canvas, maps, side, highlight, angle) {
  const g = canvas.getContext("2d"),
    w = canvas.width,
    h = canvas.height;
  const planes = maps.length / (side * side),
    yaw = (angle * Math.PI) / 180,
    pitch = 0.37;
  const cos = Math.cos(yaw),
    sin = Math.sin(yaw);
  function project(x, y, z) {
    const horizontal = x * cos + z * sin,
      depth = -x * sin + z * cos;
    return [horizontal, y * Math.cos(pitch) - depth * Math.sin(pitch)];
  }
  const depth = planes < 8 ? 2.25 : 3.6;
  const W = Math.abs(cos) + depth * Math.abs(sin);
  const H = Math.cos(pitch) + (depth * cos + Math.abs(sin)) * Math.sin(pitch);
  const scale = Math.min((w - 54) / W, (h - 54) / H);
  g.clearRect(0, 0, w, h);
  const plane = (k, border) => {
    const z = depth * (k / (planes - 1) - 0.5);
    const point = (x, y) => {
      const [u, v] = project(x / side - 0.5, y / side - 0.5, z);
      return [w / 2 + scale * u, h / 2 + scale * v];
    };
    const origin = point(0, 0),
      right = point(1, 0),
      down = point(0, 1);
    g.save();
    g.setTransform(
      right[0] - origin[0],
      right[1] - origin[1],
      down[0] - origin[0],
      down[1] - origin[1],
      ...origin,
    );
    if (!border) {
      g.globalAlpha = k === highlight ? 1 : 0.77;
      for (let y = 0; y < side; y++)
        for (let x = 0; x < side; x++) {
          g.fillStyle = tone(maps[k * side * side + y * side + x]);
          g.fillRect(x, y, 0.97, 0.97);
        }
    }
    g.lineWidth = ((border ? 5 : 1.7) * side) / scale;
    g.strokeStyle = border ? "#1d1e1d" : "#60655f";
    g.strokeRect(0, 0, side, side);
    g.restore();
  };
  for (let i = 0; i < planes; i++) plane(i, false);
  plane(highlight, true);
}

const glyph = (c) => (c === " " ? "␣" : c === "\n" ? "↵" : c);
const sayChar = (c) =>
  c === " "
    ? "space"
    : c === "\n"
      ? "end of line"
      : c === "^"
        ? "start of line"
        : c;
function characterReader(root, model, study, esc) {
  const $ = (s) => root.querySelector(s);
  const { alphabet, context, heads, depth } = model;
  const { completions } = study;
  const prompts = [
    ["Red owl · bridge", completions[0].prompt],
    ["Red owl · oak", completions[3].prompt],
    ["Blue frog · oak", completions[15].prompt],
    ["Blank page", ""],
    ["Start a sentence", "by the "],
    ["Unfamiliar animal", "by the gate, a red panda calls "],
  ];
  const positiveOptions = (n) =>
    Array.from({ length: n }, (_, i) => option(i, i + 1)).join("");
  root.innerHTML = `<div class="bench languageBench">
   <section>
    <div class="benchTitle"><h2>Prompt</h2><label class="along">Try<select id="examplePrefix">${prompts.map(([name], i) => option(i, name)).join("")}<option value="-1">Custom</option></select></label></div>
    <label class="inputLine">Input text<input id="prefix" maxlength="${context - 2}" autocomplete="off" autocapitalize="none" spellcheck="false" aria-describedby="alphabetHint"></label>
    <p id="alphabetHint" class="hint">Use spaces, commas, periods and these letters <code>${alphabet.slice(6)}</code></p>
    <div class="terminal"><small>Model output</small><p><span id="sourceText"></span><strong id="continuation"></strong><i id="cursor" aria-hidden="true"></i></p>
      <div id="generationInfo" role="status"></div></div>
    <div class="decodeActions"><button id="nextToken" class="primary">Next character</button><button id="finishLine" class="outline">Finish line</button>
     <button id="undoToken">Undo</button><button id="restart">Restart</button></div>
    <div class="pairControls"><label>Decoding<select id="strategy"><option value="greedy">Most likely</option><option value="sample">Sample · seed 17</option></select></label>
     ${range("temperature", "Temperature", 0.25, 3, 1, 0.05)}</div>
   </section>
   <section class="candidates">
    <div class="benchTitle"><h2>What comes next?</h2><small>Top 5</small></div>
    <p>Choose a character to steer the sentence. ␣ means a space and ↵ ends the line.</p>
    <div id="scores"></div>
    <details id="tokenTable" class="scoreTable"><summary>All next-character scores</summary><table><thead><tr><th>Token</th><th>Raw logit</th><th>Probability</th></tr></thead><tbody id="tokenScores"></tbody></table></details>
    <p class="hint" id="sampleHint"></p>
    <p class="hint">The vocabulary has ${alphabet.length} symbols. The start and padding symbols are excluded when decoding.</p>
   </section>
  </div>
  <section class="inside" id="lookInside">
    <div class="kicker">Inside the network</div><h2>Which earlier characters get attention?</h2>
    <p>Choose a row in the matrix. Each row is one query, each column a key. Darker cells carry more weight. Future keys are masked. Compare the same position across heads and blocks.</p>
    <div class="bench attBench"><div>
      <div class="filterChoices"><label>Block<select id="blockId">${positiveOptions(depth)}</select></label>
      <label>Head<select id="headId">${positiveOptions(heads)}</select></label></div>
      <canvas id="matrix" width="900" height="900" role="img" aria-label="Causal attention matrix. Use the query position control for an exact row."></canvas>
      ${range("queryPos", "Query position", 0, 1, 0)}
    </div>
    <div class="focusRow">
      <h3 id="attTitle"></h3>
      <div class="characterRibbon" id="keys"></div>
      <p class="hint" id="keyFocus"></p>
      <div id="strongest"></div>
      <p class="hint">Positions start at 0 with the ^ symbol. Attention mixes value vectors within one head. A high weight alone cannot establish what caused the final prediction.</p>
      <details><summary>All visible weights</summary><pre id="weights" tabindex="0"></pre></details>
    </div></div>
    <details class="deeper"><summary>Experiment · When does the owl sound like a cat?</summary>
    <p>Run the two red owl prompts with “Most likely”. Only the location changes. The red owl never appeared during training. Compare the first generated character and inspect block 2. Can you locate the first wrong decision?</p>
    <p>Try “Start a sentence”. Raise the temperature, choose “Sample” and restart the line. Temperature changes the probability spread, leaving the order of the logits intact. Most-likely decoding therefore cannot test diversity. Record the temperature, prompt, strategy and any characters you forced.</p>
    <p>For each token, the browser caches one key and one value per head and block. The width is ${model.width}, each of the ${heads} heads uses ${model.width / heads} coordinates, and the position table has ${context} rows. See the <a href="#lesson/kv_cache">cache lab</a> for the incremental computation.</p>
    </details>
  </section>`;
  const field = $("#prefix");
  const history = [];
  let net, p, generated, stopped, seed;
  function updateAttention() {
    if (!net) return;
    const block = +$("#blockId").value,
      head = +$("#headId").value;
    const rows = net.attention.map((t) => t[block][head]);
    const qi = +$("#queryPos").value;
    const weights = rows[qi];
    const strongest = argmax(weights);
    output("queryPos", qi + " · " + sayChar(net.tokens[qi]), $);
    $("#attTitle").textContent =
      "Query " + qi + " · " + sayChar(net.tokens[qi]);
    $("#keys").innerHTML = net.tokens
      .map((c, k) => {
        const w = weights[k];
        const text = w === undefined ? "masked" : pct(w);
        const label = esc(k + " · " + sayChar(c) + " · " + text);
        return `<span class="${k === qi ? "selected" : ""} ${w === undefined ? "masked" : ""}" style="background:${w === undefined ? "transparent" : attentionColor(w)};color:${w > 0.435 ? "white" : "#000"}" title="${label}">${esc(glyph(c))}</span>`;
      })
      .join("");
    $("#keyFocus").textContent =
      `${net.tokens.length - weights.length} future keys masked. The weights of the ${weights.length} visible keys sum to ${weights.reduce((a, b) => a + b, 0).toFixed(3)}.`;
    $("#strongest").innerHTML =
      `<small>Highest weight · Key ${strongest}</small><strong>${esc(glyph(net.tokens[strongest]))} <span>${esc(pct(weights[strongest]))}</span></strong>`;
    $("#weights").textContent = Array.from(
      weights,
      (v, i) =>
        `${i.toString().padStart(2)}  ${sayChar(net.tokens[i]).padEnd(13)}  ${v.toFixed(7)}`,
    ).join("\n");
    drawAttention($("#matrix"), rows, qi);
  }
  function refresh() {
    const temperature = +$("#temperature").value;
    output("temperature", temperature.toFixed(2), $);
    const valid = !!net;
    const full = valid && net.tokens.length >= context;
    const done = stopped || full || !valid;
    $("#nextToken").disabled = $("#finishLine").disabled = done;
    $("#undoToken").disabled = !history.length;
    $("#lookInside").hidden = !valid;
    $("#cursor").hidden = done;
    $("#sourceText").textContent = valid ? field.value : "";
    $("#continuation").textContent = generated + (stopped ? "↵" : "");
    $("#generationInfo").textContent = !valid
      ? "Use only characters in the vocabulary above."
      : `${net.tokens.length} / ${context} positions · ${stopped ? "End of line" : full ? "Context full" : generated.length + " generated"}`;
    const scores = $("#scores");
    $("#tokenTable").hidden = done;
    if (done) {
      scores.innerHTML = `<p class="endMessage">${!valid ? "Unsupported input" : stopped ? "End of line reached." : "Context window full."} ${valid ? "Undo or restart to try another character." : "Edit the prompt to continue."}</p>`;
      $("#sampleHint").textContent = "";
    } else {
      p = nextProbabilities(net.logits, temperature);
      $("#tokenScores").innerHTML = Array.from(p, (v, i) =>
        i < 2
          ? ""
          : `<tr><th scope="row">${esc(sayChar(alphabet[i]))}</th><td>${net.logits[i].toFixed(4)}</td><td>${(v * 100).toFixed(4)}%</td></tr>`,
      ).join("");
      const best = Array.from(p.keys())
        .slice(2)
        .sort((a, b) => p[b] - p[a])
        .slice(0, 5);
      const focus = scores.contains(document.activeElement)
        ? [...scores.children].indexOf(document.activeElement)
        : -1;
      scores.innerHTML = best
        .map(
          (i) =>
            `<button data-symbol="${i}" title="Choose ${esc(sayChar(alphabet[i]))}"><b>${esc(glyph(alphabet[i]))}</b><i><span style="width:${p[i] * 100}%"></span></i><strong>${esc(pct(p[i]))}</strong></button>`,
        )
        .join("");
      if (focus >= 0) scores.children[focus].focus({ preventScroll: true });
      $("#sampleHint").textContent =
        $("#strategy").value === "greedy"
          ? "Most likely always picks the highest bar. Higher temperatures spread probability over more characters."
          : "Sample draws from all eligible characters. Restart resets the sequence of random draws.";
    }
    if (valid) {
      $("#queryPos").max = net.tokens.length - 1;
      $("#queryPos").value = net.tokens.length - 1;
      updateAttention();
    }
  }
  function restart() {
    history.length = 0;
    stopped = false;
    generated = "";
    seed = 17;
    const valid = [...field.value].every((c) => alphabet.indexOf(c) >= 3);
    field.setAttribute("aria-invalid", String(!valid));
    net = valid ? decoder(model, field.value) : null;
    refresh();
  }
  function step(forced) {
    if (!net || stopped || net.tokens.length >= context) return;
    history.push({ generated, seed });
    p = nextProbabilities(net.logits, +$("#temperature").value);
    let id = forced;
    if (id === undefined) {
      if ($("#strategy").value === "greedy") id = argmax(p);
      else {
        // A repeatable uniform sequence for comparing two classroom trials.
        seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
        id = drawToken(p, seed / 4294967296);
      }
    }
    const c = alphabet[id];
    if (c === "\n") stopped = true;
    else {
      net.append(c);
      generated += c;
    }
  }
  $("#scores").onclick = (e) => {
    const btn = e.target.closest("[data-symbol]");
    if (!btn) return;
    step(+btn.dataset.symbol);
    refresh();
    if (stopped || net.tokens.length === context)
      $("#undoToken").focus({ preventScroll: true });
  };
  $("#nextToken").onclick = () => {
    step();
    refresh();
  };
  $("#finishLine").onclick = () => {
    if (!net) return;
    while (!stopped && net.tokens.length < context) step();
    refresh();
  };
  $("#undoToken").onclick = () => {
    const item = history.pop();
    if (!item) return;
    generated = item.generated;
    seed = item.seed;
    stopped = false;
    net = decoder(model, field.value + generated);
    refresh();
  };
  $("#restart").onclick = restart;
  field.oninput = () => {
    $("#examplePrefix").value = -1;
    restart();
  };
  $("#strategy").onchange = $("#temperature").oninput = refresh;
  $("#queryPos").oninput =
    $("#blockId").onchange =
    $("#headId").onchange =
      updateAttention;
  $("#matrix").onclick = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    $("#queryPos").value = Math.min(
      net.tokens.length - 1,
      Math.max(
        0,
        Math.floor(((e.clientY - rect.top) / rect.height) * net.tokens.length),
      ),
    );
    updateAttention();
  };
  $("#examplePrefix").onchange = (e) => {
    const i = +e.target.value;
    if (i < 0) {
      field.focus();
      return;
    }
    field.value = prompts[i][1];
    restart();
  };
  field.value = prompts[0][1];
  restart();
}

function attentionColor(weight) {
  const t = Math.sqrt(weight);
  return (
    "rgb(" +
    [229, 237, 251]
      .map((v, i) => Math.round(v + ([14, 55, 143][i] - v) * t))
      .join(",") +
    ")"
  );
}

function drawAttention(canvas, rows, query) {
  const g = canvas.getContext("2d");
  const cell = canvas.width / rows.length;
  g.fillStyle = "#faf9f4";
  g.fillRect(0, 0, canvas.width, canvas.height);
  for (const [i, row] of rows.entries()) {
    for (let j = 0; j < row.length; j++) {
      g.fillStyle = attentionColor(row[j]);
      g.fillRect(j * cell, i * cell, cell - 1, cell - 1);
    }
  }
  g.strokeStyle = "#d13e15";
  g.lineWidth = 4;
  g.strokeRect(2, query * cell + 2, (query + 1) * cell - 4, cell - 4);
}
