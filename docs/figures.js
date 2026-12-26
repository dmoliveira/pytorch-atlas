// The data come from the same small Python functions linked below each figure.
// Scales span all settings, so moving a control preserves the visual comparison.
function fmt(n) {
  const a = Math.abs(n);
  if (a && (a < 0.0001 || a >= 1e7)) return n.toExponential(2);
  return String(Number(n.toPrecision(5)));
}
function scale(figure) {
  const all = figure.frames.flatMap(([values]) => values);
  const lo = Math.min(0, ...all);
  const hi = Math.max(0, ...all);
  return { lo, hi, percent: (x) => (100 * (x - lo)) / (hi - lo) };
}

function bars({ labels }, values, { percent }, esc) {
  const zero = percent(0);
  return values
    .map((x, i) => {
      const end = percent(x);
      return `<div class="valueRow">
      <span>${esc(labels[i])}</span>
      <div aria-hidden="true" class="meterLine">
        <i class="valueFill ${x < 0 ? "negative" : ""}" style="left:${Math.min(zero, end)}%;width:${Math.abs(end - zero)}%"></i>
        <i class="valueZero" style="left:${zero}%"></i>
      </div>
      <b>${fmt(x)}</b>
    </div>`;
    })
    .join("");
}

function matrix({ labels: width }, values, { hi, lo }) {
  const extent = Math.max(hi, -lo);
  const rows = [];
  for (let i = 0; i < values.length; i += width) {
    const cells = values.slice(i, i + width).map((x) => {
      const color = x < 0 ? "253 129 74" : "27 163 152";
      return `<td style="background:rgb(${color} / ${(0.48 * Math.abs(x)) / extent})">${fmt(x)}</td>`;
    });
    rows.push(`<tr>${cells.join("")}</tr>`);
  }
  return `<table class="valueGrid" aria-labelledby="figureMeasure"><tbody>${rows.join("")}</tbody></table>`;
}

function curve({ labels, frames, inputs }, index, { hi, lo, percent }, esc) {
  const first = inputs[0],
    last = inputs.at(-1);
  const left = (i) => (100 * (inputs[i] - first)) / (last - first);
  const top = (i, j) => 100 - percent(frames[i][0][j]);
  const lines = labels.map((_, j) => {
    const coords = inputs.map((_, i) => `${left(i)},${top(i, j)}`).join(" ");
    return `<polyline points="${coords}" class="series${j}" vector-effect="non-scaling-stroke"/>`;
  });
  const dots = labels.map(
    (_, j) =>
      `<i class="dataPoint series${j}" style="left:${left(index)}%;top:${top(index, j)}%"></i>`,
  );
  const legend = labels.map(
    (label, j) =>
      `<div><i class="series${j}"></i>${esc(label)} <b>${fmt(frames[index][0][j])}</b></div>`,
  );
  // The labelled controls and legend give the current data without SVG or color.
  return `<div class="linePlot" aria-hidden="true">
    <span class="vHigh">${fmt(hi)}</span><span class="vLow">${fmt(lo)}</span>
    <span class="xStart">${first}</span><span class="xEnd">${last}</span>
    <i class="plotCursor" style="left:${left(index)}%"></i>
    ${lo < 0 && hi > 0 ? `<i class="plotZero" style="top:${100 - percent(0)}%"></i>` : ""}
    <svg viewBox="0 0 100 100" preserveAspectRatio="none">${lines.join("")}</svg>
    ${dots.join("")}
    </div><div class="plotLegend">${legend.join("")}</div>`;
}

export function setFrame(frame) {
  const control = document.querySelector("#figureInput");
  if (!control) return;
  const valid = /^\d+$/.test(frame) && Number(frame) <= Number(control.max);
  control.value = valid ? frame : control.defaultValue;
  control.dispatchEvent(new Event("input"));
}

export function renderFigure(root, { id, figure }, { esc, icon, repo, toast }) {
  const { title, measure, prompt, start, inputs, frames, control, kind } =
    figure;
  const bounds = scale(figure);
  const href = "#lesson/" + id + "/figure";
  root.innerHTML = `<figure class="workedGraphic">
    <div class="graphicActions"><small>Interactive figure</small><button type="button" data-reset>Reset</button></div>
    <h3 tabindex="-1" id="chapter-figure"><a href="${href}">${esc(title)}</a></h3>
    <p>${esc(prompt)}</p>
    <div class="figurePlot">
      <div id="figureMeasure">${esc(measure)}</div>
      <div class="figureData"></div>
    </div>
    <div class="figureControl"><label for="figureInput">${esc(control)}</label><b id="setting"></b></div>
    <div class="scrub">
      <button aria-label="Previous setting" type="button" data-step="-1">−</button>
      <input id="figureInput" type="range" min="0" max="${inputs.length - 1}" step="1" value="${start}" aria-describedby="figureMeasure">
      <button aria-label="Next setting" type="button" data-step="1">+</button>
    </div>
    <figcaption aria-live="polite" aria-atomic="true"></figcaption>
    <div class="graphicActions"><button type="button" data-share>${icon("copy", 15)} Copy figure link</button>
    <a href="${repo}/blob/main/scripts/figures/${esc(figure.source)}" target="_blank" rel="noopener">Python source ↗</a></div>
  </figure>`;
  const get = (s) => root.querySelector(s);
  const input = get("#figureInput");
  const steps = root.querySelectorAll("[data-step]");
  const draw = () => {
    const i = input.valueAsNumber;
    const [values, note] = frames[i];
    get(".figureData").innerHTML =
      kind === "grid"
        ? matrix(figure, values, bounds)
        : kind === "curve"
          ? curve(figure, i, bounds, esc)
          : bars(figure, values, bounds, esc);
    get("#setting").textContent = inputs[i];
    get("figcaption").textContent = note;
    input.setAttribute("aria-valuetext", String(inputs[i]));
    for (const b of steps) {
      const next = i + Number(b.dataset.step);
      b.setAttribute("aria-disabled", next < 0 || next >= inputs.length);
    }
    get("#chapter-figure a").href = href + "/" + i;
  };
  input.oninput = draw;
  for (const b of steps)
    b.onclick = () => {
      input.stepUp(Number(b.dataset.step));
      draw();
    };
  get("[data-reset]").onclick = () => {
    input.value = start;
    draw();
  };
  get("[data-share]").onclick = async () => {
    try {
      await navigator.clipboard.writeText(get("#chapter-figure a").href);
      toast("Figure link copied");
    } catch {
      toast("Copy the link from the figure title.");
    }
  };
  draw();
}
