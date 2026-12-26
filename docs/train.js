import {
  Trainer,
  datasets,
  sizes,
  rates,
  penalties,
  sigmoid,
} from "./training.js";
import { drawBoundary, mapPosition } from "./boundary.js";

const maxSteps = 500;
const pct = (p) => (p * 100).toFixed(1) + "%";
const choose = (id, label, values, name = (v) => v) =>
  `<label>${label}<select id="${id}">${values.map((v) => `<option value="${v}">${name(v)}</option>`).join("")}</select></label>`;
function field(id, label, initial) {
  return `<label class="scale"><span>${label}<b id="${id}Label"></b></span><input type="range" min="-2" max="2" step="0.05" value="${initial}" id="${id}"></label>`;
}
function chart(rows) {
  // Hold the horizontal scale fixed so runs with different durations can be compared.
  const top =
    Math.max(0.8, ...rows.flatMap((r) => [r.train.loss, r.validation.loss])) *
    1.04;
  const x = (n) => 56 + (488 * n) / maxSteps;
  const y = (v) => 157 - (134 * v) / top;
  const series = (key, stroke, dash) => {
    const last = rows.at(-1);
    return `<polyline stroke="${stroke}" fill="none" stroke-width="3" stroke-dasharray="${dash}" points="${rows.map((r) => x(r.step) + "," + y(r[key].loss)).join(" ")}"/><circle fill="${stroke}" cx="${x(last.step)}" cy="${y(last[key].loss)}" r="4"/>`;
  };
  return `<svg viewBox="0 0 565 194" aria-label="Mean binary cross-entropy against optimizer steps. Exact values in the run log." role="img">
    ${[0, 0.5, 1].map((t) => `<path d="M56 ${y(t * top)}H544" stroke="#c7c8c1"/><text x="46" y="${y(t * top) + 5}" text-anchor="end">${(t * top).toFixed(2)}</text>`).join("")}
    ${[0, 100, 200, 300, 400, 500].map((n) => `<text x="${x(n)}" y="182" text-anchor="middle">${n}</text>`).join("")}
    ${series("train", "#214f9c", "none")}${series("validation", "#bd3914", "7 4")}</svg>`;
}
export async function train(root, tabs, repo) {
  root.innerHTML = `<div class="wrap live train">${tabs}
  <div class="liveHeading"><div><div class="kicker">Live training · Binary classification</div><h1>Train a <em>network</em></h1></div><p>Fit two classes from scratch. Start training, then pause to inspect the boundary. Lift it into 3D to see the probability assigned to each point.</p></div>
  <div id="runBench"><p role="status">Preparing the four datasets…</p></div>
  <div class="liveNotes"><h2>Three experiments to try</h2>
  <details class="deeper"><summary>1 · Can a line separate two rings?</summary>
  <p>Choose Nested rings and Linear. Advance to 500 updates. Write down the validation score and sketch the boundary. Switch to 12 hidden units, keep the split and optimizer settings fixed and repeat. Try the 3D view. Can you find the region where the model is least certain?</p>
  <p>A line divides the plane into two half-planes. It cannot isolate a full inner circle. A hidden layer can combine several soft thresholds to make a closed contour. Compare the raw coordinates with the <a href="#lesson/kernel_map">explicit quadratic feature map</a>.</p></details>
  <details class="deeper"><summary>2 · Which spiral run generalizes?</summary>
  <p>Choose Twin spirals. Compare widths 4 and 32 at learning rate 0.1. Keep decay at 0.001. Read the loss at 50, 250 and 500 steps. A better training fit does not guarantee better results on unseen points. Inspect errors near the center using the validation overlay.</p>
  <p>After comparing results, freeze your configuration and collect a fresh test sample. This validation split has already influenced your choice.</p></details>
  <details class="deeper"><summary>3 · Can you derive the first update?</summary>
  <p>Choose Noisy XOR and Linear. At step 0, open the update details. For one point, let z = w₁x₁ + w₂x₂ + b and p = sigmoid(z). For label y, the loss derivative with respect to z is p − y. Multiply by x₁ and average across 256 training rows to obtain g₁. Compute the first w₁ update with the displayed learning rate and decay. Check with Single step.</p>
  <p>After that update, momentum matters. The next velocity equals 0.9 times its previous value plus the current mean gradient and the decay term. The neural network also applies the tanh derivative 1 − h². Follow the <a href="#lesson/hand_mlp">manual network lab</a>.</p></details>
  <h2>Run the same experiment in Python</h2>
  <p>One update uses all 256 training points. We score the other 128 without using them in the gradient. Every reset restores the same split and starting weights for each architecture. The JavaScript implementation uses a hand-written backward pass. The Python script uses PyTorch autograd and SGD with momentum 0.9. Both apply weight decay to all trainable parameters including biases. The chart shows the mean data loss.</p>
  <pre id="trainingCommand" tabindex="0"></pre>
  <div class="row"><a href="${repo}/blob/main/examples/decision_surface.py">PyTorch code ↗</a><a href="${repo}/blob/main/docs/training.js">Manual gradients ↗</a><a href="#lesson/nonlinear">XOR lesson →</a><a href="#lesson/perceptron">Perceptron lab →</a></div>
  <p class="liveCredit">Inspired by <a href="https://cs231n.github.io/neural-networks-case-study/">Stanford CS231n’s spiral case study</a> and <a href="https://playground.tensorflow.org/">TensorFlow Playground</a>. The course generates its own two-class spirals and noisy XOR data, plus scikit-learn moons and circles.</p></div></div>`;
  const el = root.querySelector("#runBench");
  let bundle;
  try {
    const response = await fetch("surfaces.json");
    if (!response.ok) throw Error();
    bundle = await response.json();
  } catch {
    el.textContent =
      "The datasets could not load. Reload this page or try the Python program below.";
    return;
  }
  if (!el.isConnected) return;
  el.innerHTML = `<div class="bench trainingBench">
  <section class="surfacePanel">
   <div class="benchTitle"><h2>Decision boundary</h2><div class="views" role="group" aria-label="Chart view"><button aria-pressed="true" id="map2">2D</button><button id="map3" aria-pressed="false">3D</button></div></div>
   <canvas width="880" height="680" id="boundary" role="img" aria-label="Class probabilities over two features. Use Inspect a point for exact coordinates and predictions."></canvas>
   <div id="compactFit"><small></small></div>
   <div class="plotFooter"><span class="dataLegend">Class 0</span><i></i><span class="dataLegend">Class 1</span>
    <select id="subset" aria-label="Points to display"><option value="train">Training points</option><option value="validation">Validation points</option><option value="none">No points</option></select>
   </div>
   <label class="scale" id="rotateLine" hidden><span>Rotation <b id="rotationValue"></b></span><input type="range" id="surfaceAngle" min="-180" max="180" value="-33" step="1"></label>
   <p class="hint" id="plotNote"></p>
   <details id="probe"><summary>Inspect a point</summary><div class="pairControls">${field("axisX", "Feature 1", 0.5)}${field("axisY", "Feature 2", 0.25)}</div><p id="probeValue" role="status"></p></details>
  </section>
  <section class="optimizer">
    <div class="benchTitle"><h2>Training</h2><small id="updates"></small></div>
    <div class="fitOptions">${choose("dataShape", "Dataset", Object.keys(datasets), (v) => datasets[v])}${choose("neurons", "Model", sizes, (v) => (v ? v + " hidden units" : "Linear"))}${choose("rate", "Learning rate", rates)}${choose("penalty", "Weight decay", penalties)}</div>
    <div class="trainButtons"><button id="runFit" class="primary">Train</button><button id="stepFit" class="outline">Single step</button><button id="finishFit" class="outline">To 500</button><button id="resetFit">Reset</button></div>
    <div id="quality"></div>
    <div id="lossLines"></div>
    <p class="hint">Solid blue is training loss. Dashed orange is validation loss. A change in any training setting restarts both models.</p>
    <div class="compareText" id="simpleBaseline"></div>
  </section></div>
  <div class="runTools"><button id="copyRun" class="outline">Copy run link</button><button id="downloadRun" class="outline">Download run log</button><span id="copied" role="status"></span></div>
  <details id="weightsView"><summary>Inspect the next update</summary><p id="parameters"></p><pre id="derivation" tabindex="0"></pre></details>
  <details id="logView"><summary>Read the learning curve</summary><div id="snapshots" class="scoreTable"></div></details>`;
  const $ = (s) => el.querySelector(s);
  const canvas = $("#boundary");
  // Keep Run and Pause in sight of the changing boundary on a small screen.
  const controls = $(".trainButtons");
  const observer = new ResizeObserver(() => {
    if (!el.isConnected) {
      observer.disconnect();
      return;
    }
    const compact = matchMedia("(max-width:850px)").matches;
    if (compact && controls.parentElement !== $("#compactFit"))
      $("#compactFit").append(controls);
    if (!compact && controls.parentElement !== $(".optimizer"))
      $(".fitOptions").after(controls);
  });
  observer.observe(el);
  let net,
    baseline,
    history,
    running = false,
    animation,
    lastTick = 0,
    three = false;
  const inputs = ["dataShape", "neurons", "rate", "penalty"];
  const [dataset, size, eta, decay, at, view, rotation, subset] =
    location.hash.split("/")[2]?.split(",") || [];
  const defaults = [dataset, size, eta, decay];
  const fallback = ["moons", 12, 0.1, 0.001];
  for (const [k, field] of inputs.entries()) {
    const input = $("#" + field);
    input.value = defaults[k] ?? fallback[k];
    if (input.selectedIndex < 0) input.value = fallback[k];
    input.onchange = () => reset();
  }
  three = view === "3d";
  if (["validation", "none"].includes(subset)) $("#subset").value = subset;
  if (Number.isInteger(+rotation) && Math.abs(+rotation) <= 180)
    $("#surfaceAngle").value = rotation;
  function showPlot() {
    const rotate = +$("#surfaceAngle").value;
    const subset = $("#subset").value;
    const points = net.points[subset] || [];
    const xy = [$("#axisX"), $("#axisY")].map((field) => +field.value);
    drawBoundary(
      canvas,
      net,
      baseline,
      points,
      $("#probe").open ? xy : null,
      three ? rotate : null,
    );
    $("#rotationValue").textContent = rotate + "°";
    $("#axisXLabel").textContent = xy[0].toFixed(2);
    $("#axisYLabel").textContent = xy[1].toFixed(2);
    $("#probeValue").textContent =
      `Class 1 probability ${(sigmoid(net.logit(...xy)) * 100).toFixed(2)}%. Logit ${net.logit(...xy).toFixed(4)}.`;
    $("#rotateLine").hidden = !three;
    $("#map2").setAttribute("aria-pressed", !three);
    $("#map3").setAttribute("aria-pressed", three);
    $(".surfacePanel h2").textContent = three
      ? "Class 1 probability"
      : "Decision boundary";
    $("#plotNote").textContent = three
      ? "Height and color both show the probability of class 1. Rotate the surface with the slider or drag it."
      : "The dark contour is the 50% boundary when present. " +
        (baseline ? "The dashed line is a linear baseline. " : "") +
        "Choose a point to inspect its probability.";
  }
  function detail() {
    if ($("#weightsView").open) {
      const i = 0,
        g = net.backward()[i],
        w = net.weights[i],
        v = net.velocity[i],
        l2 = net.config.decay * w;
      const nextV = 0.9 * v + g + l2;
      const f = (x) => x.toFixed(7);
      $("#parameters").textContent =
        `${net.weights.length} trainable parameters. Follow the first input weight. All values below refer to the current state.${net.step === maxSteps ? " The next update is hypothetical at the run limit." : ""}`;
      $("#derivation").textContent =
        `current w     ${f(w)}\nmean gradient ${f(g)}\ndecay × w     ${f(l2)}\nvelocity      ${f(v)}\nnext velocity = 0.9 × velocity + gradient + decay × w\n              = ${f(nextV)}\nnext w        = w − ${net.config.rate} × next velocity\n              = ${f(w - net.config.rate * nextV)}`;
    }
    if ($("#logView").open) {
      const rows = history.filter(
        (r) => r.step <= 1 || r.step % 25 === 0 || r.step === net.step,
      );
      $("#snapshots").innerHTML =
        `<table><thead><tr><th>Step</th><th>Train loss</th><th>Val. loss</th><th>Val. hits</th></tr></thead><tbody>${rows.map((r) => `<tr><th scope="row">${r.step}</th><td>${r.train.loss.toFixed(5)}</td><td>${r.validation.loss.toFixed(5)}</td><td>${r.validation.hits}</td></tr>`).join("")}</tbody></table>`;
    }
  }
  function render() {
    const cur = history.at(-1);
    $("#copied").textContent = "";
    const limit = net.step === maxSteps;
    const { name, width, rate, decay } = net.config;
    $("#compactFit small").textContent = $("#updates").textContent =
      `Step ${cur.step} / ${maxSteps}`;
    $("#stepFit").disabled = $("#finishFit").disabled = limit;
    $("#runFit").textContent = running ? "Pause" : limit ? "Replay" : "Train";
    $("#quality").innerHTML = ["train", "validation"]
      .map((phase) => {
        const metric = cur[phase],
          n = net.points[phase].length;
        return `<div><small>${phase === "train" ? "Training" : "Validation"}</small><strong>${pct(metric.hits / n)}</strong><span>${metric.hits} / ${n} correct</span><span>Loss ${metric.loss.toFixed(4)}</span></div>`;
      })
      .join("");
    $("#simpleBaseline").textContent = baseline
      ? `Linear baseline at the same step · ${cur.linear.hits} / 128 validation points correct.`
      : "This is the linear baseline. Choose a hidden layer to compare both models.";
    $("#lossLines").innerHTML = chart(history);
    root.querySelector("#trainingCommand").textContent =
      `python examples/decision_surface.py --data ${name} --width ${width} --steps ${net.step} --rate ${rate} --decay ${decay}`;
    showPlot();
    detail();
  }
  function advance(n) {
    for (let i = 0; i < n && net.step < maxSteps; i++) {
      net.update();
      baseline?.update();
      const row = net.metrics();
      if (baseline) row.linear = baseline.evaluate(baseline.points.validation);
      history.push(row);
    }
    if (net.step === maxSteps) stop();
    render();
  }
  function stop() {
    running = false;
    cancelAnimationFrame(animation);
  }
  function reset(step = 0) {
    stop();
    const [name, width, rate, decay] = inputs.map((id) => $("#" + id).value);
    net = new Trainer(bundle, name, +width, +rate, +decay);
    baseline = +width ? new Trainer(bundle, name, 0, +rate, +decay) : null;
    history = [net.metrics()];
    if (baseline)
      history[0].linear = baseline.evaluate(baseline.points.validation);
    $("#copied").textContent = "";
    advance(step);
  }
  function tick(time) {
    if (!el.isConnected || !running) return;
    if (time - lastTick >= 65) {
      lastTick = time;
      advance(4);
    }
    if (running) animation = requestAnimationFrame(tick);
  }
  $("#runFit").onclick = () => {
    if (running) {
      stop();
      render();
      return;
    }
    if (net.step === maxSteps) reset();
    running = true;
    $("#runFit").textContent = "Pause";
    animation = requestAnimationFrame(tick);
  };
  $("#stepFit").onclick = () => {
    stop();
    advance(1);
  };
  $("#finishFit").onclick = () => {
    stop();
    advance(maxSteps - net.step);
  };
  $("#resetFit").onclick = () => reset();
  $("#weightsView").ontoggle = $("#logView").ontoggle = detail;
  $("#map2").onclick = () => {
    three = false;
    showPlot();
  };
  $("#map3").onclick = () => {
    three = true;
    showPlot();
  };
  $("#subset").onchange =
    $("#probe").ontoggle =
    $("#axisX").oninput =
    $("#axisY").oninput =
    $("#surfaceAngle").oninput =
      showPlot;
  let drag;
  canvas.onpointerdown = (e) => {
    if (e.button !== 0) return;
    const rect = canvas.getBoundingClientRect();
    if (three) {
      drag = [e.clientX, +$("#surfaceAngle").value];
      canvas.setPointerCapture(e.pointerId);
    } else {
      const [x, y] = mapPosition(
        (e.clientX - rect.x) / rect.width,
        (e.clientY - rect.y) / rect.height,
      );
      $("#axisX").value = x;
      $("#axisY").value = y;
      $("#probe").open = true;
      showPlot();
    }
  };
  canvas.onpointermove = (e) => {
    if (!drag) return;
    $("#surfaceAngle").value =
      ((((Math.round(drag[1] + e.clientX - drag[0]) + 540) % 360) + 360) %
        360) -
      180;
    showPlot();
  };
  canvas.onlostpointercapture =
    canvas.onpointercancel =
    canvas.onpointerup =
      () => {
        drag = null;
      };
  $("#downloadRun").onclick = () => {
    const log = {
      ...net.config,
      momentum: 0.9,
      trainingRows: net.points.train.length,
      validationRows: net.points.validation.length,
      history,
      weights: Array.from(net.weights),
    };
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([JSON.stringify(log, null, 2)], { type: "application/json" }),
    );
    a.download = `atlas-${net.config.name}-${net.config.width}units-${net.step}steps.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  $("#copyRun").onclick = async () => {
    stop();
    render();
    const uri = new URL(location.href);
    uri.search = "";
    uri.hash =
      "live/train/" +
      [
        ...inputs.map((id) => $("#" + id).value),
        net.step,
        three ? "3d" : "2d",
        $("#surfaceAngle").value,
        $("#subset").value,
      ].join(",");
    try {
      await navigator.clipboard.writeText(uri.href);
      $("#copied").textContent = `Copied settings and step ${net.step}.`;
    } catch {
      $("#copied").textContent = uri.href;
    }
  };
  reset(Number.isInteger(+at) && +at >= 0 && +at <= maxSteps ? +at : 0);
}
