import { experiments, drawExperiment } from "./experiments.js";
// All labels, numeric readouts and film frames use these same calculations.
export const demos = {
  descent: [
    "Gradient descent",
    "descent",
    "Follow a point on L = x² + 0.5y². A full step subtracts η(2x, y). Try η above one, then rotate the surface.",
    [
      ["Learning rate", 0.05, 1.1, 0.05, 0.7],
      ["Steps", 0, 10, 1, 4],
      ["Rotation", 0, 360, 1, 32],
    ],
  ],
  tensors: [
    "Tensor shapes",
    "shapes",
    "Count the scalar values in a three-dimensional array. Doubling just one axis doubles storage.",
    [
      ["Rows", 1, 8, 1, 4],
      ["Columns", 1, 8, 1, 5],
      ["Depth", 1, 6, 1, 3],
      ["Rotation", 0, 360, 1, 36],
    ],
  ],
  fit: [
    "Linear regression",
    "regression",
    "Fit the blue observations with an orange line. The vertical segments are residuals. Minimize their mean square.",
    [
      ["Slope", -1, 2, 0.1, 0.5],
      ["Intercept", -2, 3, 0.1, 0.4],
    ],
  ],
  kernels: [
    "Convolution window",
    "kernels",
    "Slide a vertical edge detector over a step image. Each row of the kernel is [−1, 0, 1]. Compare both flat regions with the boundary.",
    [
      ["Left column", 0, 6, 1, 3],
      ["Top row", 0, 4, 1, 2],
      ["Intensity", 0, 5, 1, 1],
    ],
  ],
  signals: [
    "Sample a signal",
    "spectrum",
    "Orange points are samples of a continuous sinusoid over one second. Push the frequency past half the sample rate to see aliasing.",
    [
      ["Frequency (Hz)", 1, 16, 1, 5],
      ["Samples / second", 4, 48, 1, 15],
    ],
  ],
  threshold: [
    "Decision threshold",
    "threshold",
    "Orange observations are defects. Flag scores at or above the vertical line. A miss costs five and a false alarm costs one.",
    [["Threshold", 0, 1, 0.01, 0.5]],
  ],
  cosine: [
    "Vector similarity",
    "cosine",
    "The blue query lies along the horizontal axis. Change the candidate length without changing its angle. Which score stays still?",
    [
      ["Angle (°)", 0, 180, 1, 50],
      ["Length", 0.1, 3, 0.1, 2],
    ],
  ],
  attention: [
    "Causal attention",
    "attention",
    "Each row distributes one unit of attention across keys. Here scores are −|query − key| divided by temperature before masking. Lower temperatures sharpen the distribution.",
    [
      ["Temperature", 0.1, 4, 0.1, 1],
      ["Causal mask (0 off, 1 on)", 0, 1, 1, 1],
      ["Inspect row", 1, 5, 1, 4],
    ],
  ],
  shards: [
    "Distributed sampling",
    "sampler",
    "Assign successive indices to ranks in turn. Orange outlines mark repeated records added to equalize shard sizes. Turn on dropping to omit the tail instead.",
    [
      ["Records", 6, 24, 1, 10],
      ["Ranks", 2, 5, 1, 3],
      ["Drop tail (0 off, 1 on)", 0, 1, 1, 0],
    ],
  ],
  memory: [
    "Training memory",
    "precision",
    "Estimate parameter, gradient and optimizer storage with two float32 moment buffers and gradients in parameter precision. Activations, temporary buffers and master weights are excluded.",
    [
      ["Parameters (millions)", 1, 500, 1, 80],
      ["Bytes per parameter", 2, 4, 2, 4],
    ],
  ],
  ...experiments,
};
const tau = 2 * Math.PI,
  orange = "#e7431c",
  blue = "#2357af",
  ink = "#242424",
  green = "#197961";
export function draw(c, id, args) {
  const [a, b, d, e] = args,
    w = c.canvas.width;
  c.save();
  c.scale(w / 660, w / 660);
  c.fillStyle = "#fbfaf6";
  c.fillRect(0, 0, 660, 360);
  const path = (points, color = ink, width = 1, fill = null) => {
    c.beginPath();
    points.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
    c.lineWidth = width;
    c.strokeStyle = color;
    if (fill) {
      c.closePath();
      c.fillStyle = fill;
      c.fill();
    }
    c.stroke();
  };
  const dot = (x, y, r = 5, color = ink) => {
    c.beginPath();
    c.arc(x, y, r, 0, tau);
    c.fillStyle = color;
    c.fill();
  };
  const txt = (s, x, y, color = ink, size = 16) => {
    c.font = `500 ${size}px monospace`;
    c.fillStyle = color;
    c.textAlign = "center";
    c.textBaseline = "middle";
    c.fillText(s, x, y);
  };
  const rect = (x, y, width, height, color) => {
    c.fillStyle = color;
    c.fillRect(x, y, width, height);
  };
  const series = (n, f) => Array.from({ length: n }, (_, i) => f(i));
  const grid = () => {
    for (let i = 30; i < 660; i += 30)
      path(
        [
          [i, 0],
          [i, 360],
        ],
        "#e7e5dd",
      );
    for (let i = 30; i < 360; i += 30)
      path(
        [
          [0, i],
          [660, i],
        ],
        "#e7e5dd",
      );
  };
  const fmt = (x) => x.toFixed(2);
  let result = "";
  if (id === "descent" || id === "tensors") {
    const angle = ((id === "descent" ? d : e) * tau) / 360;
    const project = (x, y, z) => [
      330 + (x * Math.cos(angle) - y * Math.sin(angle)) * 50,
      200 + (x * Math.sin(angle) + y * Math.cos(angle)) * 18 - z * 11,
    ];
    if (id === "descent") {
      const bowl = (x, y) => project(x, y, x * x + 0.5 * y * y - 3);
      for (let j = -3; j <= 3.01; j += 0.25) {
        path(
          series(49, (i) => bowl(j, i / 8 - 3)),
          "#466187aa",
        );
        path(
          series(49, (i) => bowl(i / 8 - 3, j)),
          "#466187aa",
        );
      }
      const pts = series(b + 1, (i) => [
        2.25 * (1 - 2 * a) ** i,
        2.5 * (1 - a) ** i,
      ]);
      const visible = pts
        .filter(([x, y]) => Math.abs(x) <= 3 && Math.abs(y) <= 3)
        .map(([x, y]) => bowl(x, y));
      path(visible, orange, 3);
      visible.forEach(([x, y], i) => {
        dot(x, y, 8, "white");
        dot(x, y, 6, i === b ? ink : orange);
      });
      const [x, y] = pts.at(-1);
      result = `Step ${b} · x = ${fmt(x)}, y = ${fmt(y)} · Loss ${(x * x + (y * y) / 2).toPrecision(4)}${visible.length <= b ? " · Left the plot" : ""}`;
    } else {
      const pos = (x, y, z) =>
        project((x - a / 2) * 0.88, (y - b / 2) * 0.88, (z - d / 2) * 1.5 + 1);
      for (let k = 0; k <= d; k++) {
        for (let i = 0; i <= a; i++)
          path([pos(i, 0, k), pos(i, b, k)], blue, 1.2);
        for (let j = 0; j <= b; j++)
          path([pos(0, j, k), pos(a, j, k)], blue, 1.2);
      }
      for (let i = 0; i <= a; i++)
        for (let j = 0; j <= b; j++)
          path([pos(i, j, 0), pos(i, j, d)], "#2156a444");
      for (let i = 0; i < a; i++)
        for (let j = 0; j < b; j++) dot(...pos(i + 0.5, j + 0.5, d), 4, orange);
      result = `${a} × ${b} × ${d} = ${a * b * d} scalars · ${4 * a * b * d} bytes in float32`;
    }
  } else if (id === "fit") {
    grid();
    const xy = (x, y) => [330 + x * 60, 200 - 24 * y];
    path([
      [0, 200],
      [660, 200],
    ]);
    path([
      [330, 0],
      [330, 360],
    ]);
    let mse = 0;
    for (let i = -4; i <= 4; i++) {
      const y = 1.1 * i + 1 + Math.sin(i * 7) * 0.7;
      const guess = a * i + b;
      mse += (guess - y) ** 2 / 9;
      path([xy(i, y), xy(i, guess)], "#888", 2);
      dot(...xy(i, y), 6, blue);
    }
    path([xy(-6, b - 6 * a), xy(6, b + 6 * a)], orange, 3);
    result = `ŷ = ${a}x + (${b}) · Mean squared error ${mse.toFixed(3)}`;
  } else if (id === "kernels") {
    let sum = 0;
    for (let y = 0; y < 7; y++)
      for (let x = 0; x < 9; x++) {
        let inside = x >= a && x < a + 3 && y >= b && y < b + 3;
        const val = x >= 4 ? d : 0;
        rect(
          65 + x * 41,
          39 + y * 41,
          39,
          39,
          inside ? "#ffceac" : val ? "#b2cdf8" : "#e7e6e0",
        );
        txt(val, 84 + x * 41, 58 + y * 41);
        if (inside) sum += val * (x - a - 1);
      }
    c.strokeStyle = orange;
    c.lineWidth = 3;
    c.strokeRect(64 + a * 41, 38 + b * 41, 123, 123);
    txt("KERNEL", 538, 89);
    for (let i = 0; i < 3; i++) txt("−1   0   1", 538, 132 + 32 * i, blue);
    txt("Σ = " + sum, 538, 267, orange, 25);
    result = `Window at (${a}, ${b}) · Output ${sum} · Feature map 5 × 7`;
  } else if (id === "signals") {
    grid();
    const f = (t) => [40 + t * 580, 180 - 105 * Math.sin(t * tau * a)];
    path(
      series(601, (i) => f(i / 600)),
      blue,
      2,
    );
    const points = series(b + 1, (i) => f(i / b));
    path(points, orange, 2);
    points.forEach((p) => dot(...p, 5, orange));
    result = `Nyquist ${b / 2} Hz · Folded frequency ${Math.abs(a - b * Math.round(a / b))} Hz${a * 2 === b ? " · Zero samples at this phase" : ""}`;
  } else if (id === "threshold") {
    let fp = 0,
      fn = 0,
      tp = 0;
    const X = (x) => 55 + x * 550;
    rect(X(a), 57, 550 * (1 - a), 220, "#d8e9e2");
    path(
      [
        [X(a), 40],
        [X(a), 280],
      ],
      green,
      3,
    );
    path([
      [55, 280],
      [605, 280],
    ]);
    for (let j = 0; j <= 10; j++) txt(j / 10, X(j / 10), 303);
    [0.1, 0.31, 0.4, 0.6, 0.7, 0.9].forEach((s, i) => {
      const y = [0, 1, 0, 0, 1, 1][i];
      if (s >= a) {
        if (y) tp++;
        else fp++;
      } else if (y) fn++;
      dot(X(s), y ? 135 : 220, 11, y ? orange : blue);
      txt(s, X(s), y ? 104 : 190);
    });
    result = `${tp} caught · ${fn} missed · ${fp} false alarms · Cost ${fp + fn * 5}`;
  } else if (id === "cosine") {
    grid();
    let u = Math.cos((a * tau) / 360),
      v = Math.sin((a * tau) / 360);
    path([
      [30, 285],
      [630, 285],
    ]);
    path([
      [330, 305],
      [330, 30],
    ]);
    for (const [x, y, color] of [
      [1, 0, blue],
      [b * u, b * v, orange],
    ]) {
      path(
        [
          [330, 285],
          [330 + 84 * x, 285 - 84 * y],
        ],
        color,
        4,
      );
      dot(330 + 84 * x, 285 - 84 * y, 8, color);
    }
    result = `Cosine ${fmt(u)} · Dot product ${fmt(b * u)} · Distance ${fmt(Math.hypot(1 - b * u, b * v))}`;
  } else if (id === "attention") {
    for (let i = 0; i < 5; i++) {
      let row = series(5, (j) =>
          b && j > i ? 0 : Math.exp(-Math.abs(i - j) / a),
        ),
        sum = row.reduce((x, y) => x + y);
      txt("Q" + (i + 1), 123, 81 + i * 55, i === d - 1 ? orange : ink);
      row.forEach((n, j) => {
        let p = n / sum;
        if (!i) txt("K" + (j + 1), 202 + j * 73, 30);
        rect(
          167 + j * 73,
          55 + i * 55,
          69,
          51,
          n ? `rgba(38,80,165,${0.1 + 0.9 * p})` : "#e9e7df",
        );
        txt(
          n ? fmt(p) : "×",
          202 + j * 73,
          81 + i * 55,
          p > 0.48 ? "white" : ink,
        );
      });
      if (i === d - 1) {
        c.strokeStyle = orange;
        c.lineWidth = 3;
        c.strokeRect(162, 51 + i * 55, 372, 59);
        result = `Query ${d} · ${row.filter(Boolean).length} visible keys · Self weight ${fmt(row[i] / sum)} · Row sum 1`;
      }
    }
  } else if (id === "shards") {
    const count = (d ? Math.floor : Math.ceil)(a / b),
      width = Math.min(60, 500 / count);
    for (let i = 0; i < b; i++) {
      txt("Rank " + i, 63, 180 + (i - (b - 1) / 2) * 60);
      for (let j = 0; j < count; j++) {
        let n = i + j * b,
          x = 127 + j * width,
          y = 180 + (i - (b - 1) / 2) * 60;
        rect(x, y - 19, width - 5, 38, "#d7e6f9");
        if (n >= a) {
          c.strokeStyle = orange;
          c.lineWidth = 3;
          c.strokeRect(x, y - 19, width - 5, 38);
        }
        txt(n % a, x + (width - 5) / 2, y);
      }
    }
    result = `${count} per rank · ${count * b} total · ${Math.abs(count * b - a)} ${d ? "dropped" : "repeated"}`;
  } else if (id === "memory") {
    const sizes = [a * b, a * b, 8 * a],
      total = sizes.reduce((x, y) => x + y);
    sizes.forEach((n, i) => {
      let y = 78 + 95 * i;
      txt(["Weights", "Gradients", "Moments"][i], 88, y);
      rect(
        167,
        y - 18,
        (340 * n) / Math.max(...sizes),
        36,
        [blue, orange, green][i],
      );
      txt(n + " MB", 568, y);
    });
    result = `Estimated storage ${(total / 1000).toFixed(3)} GB · ${2 * b + 8} bytes per parameter`;
  } else {
    result = drawExperiment(id, args, {
      c,
      path,
      dot,
      txt,
      rect,
      grid,
      series,
      orange,
      blue,
    });
  }
  c.restore();
  return result;
}
// A time-scaled physical signal and the ideal baseband reconstruction.
// Integer samples of sin(2πft) cannot distinguish f from f + k·sampleRate.
function compareSignals(root, sliders) {
  const comparison = document.createElement("section");
  comparison.className = "ear";
  comparison.innerHTML = `<h3>Listen for aliasing</h3>
  <p>Try 11 Hz at 15 samples per second. Hear the source, then its ideal reconstruction, both sped up 80 times. At a multiple of half the sampling rate, this zero-phase sine is sampled at zero and the second segment is silent.</p>
  <audio controls preload="metadata" aria-label="Original signal followed by its reconstructed samples"></audio><p class="frequencies"></p>`;
  root.append(comparison);
  const audio = comparison.querySelector("audio");
  let previous;
  window.addEventListener(
    "hashchange",
    () => {
      if (previous) URL.revokeObjectURL(previous);
    },
    { once: true },
  );
  return () => {
    const [f, rate] = sliders.map((s) => +s.value);
    const folded = f - rate * Math.round(f / rate);
    const restored = (2 * f) % rate === 0 ? 0 : folded;
    const sampleRate = 16000;
    const bytes = new ArrayBuffer(44 + sampleRate * 2 * 3);
    const view = new DataView(bytes);
    const text = (offset, value) =>
      [...value].forEach((ch, i) =>
        view.setUint8(offset + i, ch.charCodeAt(0)),
      );
    text(0, "RIFF");
    text(8, "WAVEfmt ");
    text(36, "data");
    for (const [offset, value] of [
      [4, bytes.byteLength - 8],
      [16, 16],
      [24, sampleRate],
      [28, 2 * sampleRate],
      [40, bytes.byteLength - 44],
    ])
      view.setUint32(offset, value, true);
    for (const [offset, value] of [
      [20, 1],
      [22, 1],
      [32, 2],
      [34, 16],
    ])
      view.setUint16(offset, value, true);
    for (let i = 0; i < sampleRate * 3; i++) {
      const t = i / sampleRate;
      const local = t % 1.5;
      const gain = Math.max(0, Math.min(1, local * 40, (1.25 - local) * 40));
      const hz = 80 * (t < 1.5 ? f : restored);
      view.setInt16(
        44 + i * 2,
        Math.round(3500 * gain * Math.sin(tau * local * hz)),
        true,
      );
    }
    if (previous) URL.revokeObjectURL(previous);
    previous = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
    audio.src = previous;
    comparison.querySelector(".frequencies").textContent =
      `First ${80 * f} Hz · Then ${restored ? Math.abs(80 * restored) + " Hz" : "silence"}`;
  };
}
export function mount(id, root, preset, inline = false) {
  const [name, lesson, caption, fields] = demos[id];
  root.innerHTML = `<div class="simulation"><div><div class="drawing"><canvas aria-label="${name} diagram" role="img" width="1320" height="720"></canvas></div><button type="button" class="magnify" aria-pressed="false">Enlarge diagram</button><output aria-live="polite"></output></div>
 <div class="controls"><h3>${name}</h3><p>${caption}${["descent", "tensors"].includes(id) ? " Drag the plot to rotate." : ""}</p>${fields.map(([label, min, max, step, value]) => `<label>${label} <b></b><input type="range" aria-label="${label}" min="${min}" max="${max}" step="${step}" value="${value}"></label>`).join("")}
 <div class="row"><button class="outline" id="reset">Reset</button>${inline ? `<a href="#play/${id}">Open playground →</a>` : `<a href="#lesson/${lesson}">Python lab →</a>`}</div></div></div>`;
  const canvas = root.querySelector("canvas"),
    sliders = [...root.querySelectorAll("input")];
  if (
    preset?.length === sliders.length &&
    preset.every(
      (v, i) => Number.isFinite(v) && v >= fields[i][1] && v <= fields[i][2],
    )
  ) {
    sliders.forEach((s, i) => (s.value = preset[i]));
  }
  const zoom = root.querySelector(".magnify"),
    drawing = root.querySelector(".drawing");
  zoom.onclick = () => {
    const on = drawing.classList.toggle("magnified");
    zoom.setAttribute("aria-pressed", on);
    zoom.textContent = on ? "Fit diagram" : "Enlarge diagram";
    if (on) {
      drawing.tabIndex = 0;
      drawing.scrollLeft = (drawing.scrollWidth - drawing.clientWidth) / 2;
      drawing.focus({ preventScroll: true });
    } else {
      drawing.removeAttribute("tabindex");
      drawing.scrollLeft = 0;
    }
  };
  const audioUpdate = id === "signals" ? compareSignals(root, sliders) : null;
  const update = () => {
    audioUpdate?.();
    root.querySelector("output").textContent = draw(
      canvas.getContext("2d"),
      id,
      sliders.map((s) => +s.value),
    );
    sliders.forEach((s) => (s.previousElementSibling.textContent = s.value));
    if (inline)
      root.querySelector(".controls a").href =
        "#play/" + id + "/" + sliders.map((s) => s.value).join(",");
  };
  sliders.forEach((s) => (s.oninput = update));
  root.querySelector("#reset").onclick = () => {
    sliders.forEach((s, i) => (s.value = fields[i][4]));
    update();
  };
  if (["descent", "tensors", "margin", "lowrank"].includes(id)) {
    canvas.style.cursor = "grab";
    canvas.style.touchAction = "pan-y";
    let start;
    canvas.onpointerdown = (evt) => {
      if (
        drawing.classList.contains("magnified") &&
        evt.pointerType !== "mouse"
      )
        return;
      canvas.setPointerCapture(evt.pointerId);
      start = evt.clientX - Number(sliders.at(-1).value);
    };
    canvas.onpointermove = (evt) => {
      if (canvas.hasPointerCapture(evt.pointerId)) {
        sliders.at(-1).value = (evt.clientX - start + 1080) % 360;
        update();
      }
    };
  }
  update();
}
