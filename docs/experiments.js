// Each studio has a named Python counterpart. Parameters, challenges and drawings
// share an explicit coordinate model so the printed guide works without a canvas.
export const experiments = {
  graph: [
    "Backpropagation",
    "scalar_graph",
    "Trace y = x² + x from left to right. Orange labels show sensitivities flowing back to x. The two curved branches use the same input.",
    [
      ["Input x", -3, 4, 0.25, 2],
      ["Backward pass (0 off, 1 on)", 0, 1, 1, 1],
    ],
  ],
  bigram: [
    "Next character",
    "bigrams",
    "Six robot names define a transition table. Pick the previous symbol, then smooth its counts. A dot stands for a word boundary.",
    [
      ["Previous symbol index", 0, 7, 1, 6],
      ["Pseudo-count", 0, 3, 0.25, 0.25],
    ],
  ],
  merges: [
    "Byte-pair encoding",
    "byte_pairs",
    "Train on the same tiny corpus as the lab. Replay the first few rules on “orbital orbit”. Rows show how chunks grow. Each box is one token. An underscore marks a space.",
    [["Merges", 0, 6, 1, 3]],
  ],
  activation: [
    "Signal propagation",
    "init_depth",
    "Each ReLU layer retains approximately gain² / 2 of the incoming second moment under the assumptions in the lab. Compare three expected trajectories on a log scale.",
    [
      ["Weight gain", 0.8, 1.8, 0.01, 1.3],
      ["Depth", 1, 30, 1, 20],
    ],
  ],
  margin: [
    "Feature lifting",
    "kernel_map",
    "Lift two rings along a radius-squared axis. The horizontal plane thresholds that feature. Drag the scene to rotate it. Change the threshold and count the wrong predictions.",
    [
      ["Radius² cutoff", 0, 1.3, 0.05, 0.55],
      ["Lift", 0, 1, 0.05, 0.8],
      ["Rotation", 0, 360, 1, 28],
    ],
  ],
  cluster: [
    "K-means",
    "lloyd",
    "Two depots serve seven addresses on a line. Follow each assignment and mean update. Switch the starting location to test a different local optimum.",
    [
      ["Iterations", 0, 5, 1, 1],
      ["Second start", 1, 15, 1, 1],
    ],
  ],
  tree: [
    "Split a tree",
    "cart",
    "Eight packages are sorted by weight. Slide the partition through all seven gaps. The lower panel measures each split’s reduction in Gini impurity.",
    [
      ["Last row on left", 1, 7, 1, 2],
      ["Flip first label", 0, 1, 1, 0],
    ],
  ],
  calibrate: [
    "Forecast quality",
    "brier",
    "Move a constant probability forecast across ten observations. The curve is mean squared error of the probabilities. Can a confident forecast do worse than a cautious one?",
    [
      ["Probability", 0.01, 0.99, 0.01, 0.9],
      ["Rainy days", 1, 9, 1, 7],
    ],
  ],
  patches: [
    "Patch embeddings",
    "patches",
    "Slice an 8 × 8 grayscale digit into square patches. The colored outlines map one patch to its slot in the ordered sequence. The class token gets its own slot.",
    [
      ["Patch exponent (size = 2ⁿ)", 0, 3, 1, 2],
      ["Inspect pixel index", 0, 63, 1, 18],
    ],
  ],
  memorygate: [
    "LSTM retention",
    "lstm_cell",
    "Close the input gate. The old cell state is multiplied by the forget factor at each step. Compare it with the visible hidden signal, which also passes through tanh and an output gate.",
    [
      ["Forget factor", 0, 1, 0.01, 0.91],
      ["Output gate", 0, 1, 0.05, 0.7],
      ["Steps", 1, 30, 1, 10],
    ],
  ],
  contrast: [
    "Contrastive pairs",
    "contrastive",
    "A query scores three candidates by cosine similarity. Rotate its positive match. Adjust temperature to see when extra confidence helps or hurts.",
    [
      ["Positive angle (°)", 0, 180, 1, 25],
      ["Temperature", 0.05, 1.5, 0.05, 0.4],
    ],
  ],
  neighbors: [
    "Graph messages",
    "gcn",
    "Follow a pulse through a path of four sensors. Each edge gets weight 1 / √(degreeᵢ × degreeⱼ). Inspect early rounds and try removing the self-loops.",
    [
      ["Propagation steps", 0, 8, 1, 2],
      ["Self-loops (0 off, 1 on)", 0, 1, 1, 1],
    ],
  ],
  bellman: [
    "Grid rewards",
    "bellman",
    "The center is blocked. A robot receives one on entry into the flag. Each synchronous sweep uses the last table, carrying values one step farther from the goal.",
    [
      ["Sweeps", 0, 6, 1, 2],
      ["Discount", 0.1, 1, 0.05, 0.9],
    ],
  ],
  latent: [
    "Latent draws",
    "reparam",
    "Transform standard Gaussian draws with z = μ + σ ε. Move a normal curve away from the blue reference prior and see how the KL penalty changes.",
    [
      ["Mean μ", -2, 2, 0.1, 0.7],
      ["Standard deviation σ", 0.2, 1.8, 0.1, 0.8],
    ],
  ],
  diffusion: [
    "Two-point diffusion",
    "posterior",
    "The clean signal is either −1 or +1. Set the signal strength a and observe a noisy value y. The shaded curves show the two equally likely origins with variance 1 − a².",
    [
      ["Signal strength a", 0, 0.99, 0.01, 0.65],
      ["Observation y", -2, 2, 0.05, 0.4],
    ],
  ],
  lowrank: [
    "Low-rank adaptation",
    "lora",
    "Adapt a frozen 12 × 16 projection. Only the orange and blue factors are trained. Their product has rank at most r. Compare parameter counts before merging.",
    [
      ["Rank r", 1, 12, 1, 2],
      ["Rotation", 0, 360, 1, 18],
    ],
  ],
};

// The output check asks for a value at a different setting from the default.
// Last field is a derivation, also available without answering.
export const challenges = {
  descent: [
    "Start at x = 2.25. For a learning rate of 0.6 and one update on this loss, what is the new x?",
    -0.45,
    "The x derivative is 2x. Subtracting 0.6 × 4.5 from 2.25 gives −0.45.",
  ],
  tensors: [
    "A float32 tensor has 6 rows, 4 columns and depth 2. How many bytes do its elements occupy?",
    192,
    "6 × 4 × 2 = 48 elements. Four bytes per float32 element give 192 bytes, excluding metadata.",
  ],
  fit: [
    "At x = 0 the observed y is 1. For slope 1.2 and intercept −0.5, what is this point’s squared residual before averaging?",
    2.25,
    "The line predicts −0.5. Squaring 1 − (−0.5) gives 2.25. This is one of the nine terms in the mean.",
  ],
  kernels: [
    "Set the left column to 2 and the intensity to 4. What is the output of the edge filter?",
    12,
    "Each row under the filter reads [0, 0, 4]. The right minus left difference is 4 per row and there are three rows.",
  ],
  signals: [
    "Sample an 11 Hz sinusoid at 15 samples per second. What frequency in Hz appears after folding?",
    4,
    "The nearest multiple of the sampling rate is 15. The folded magnitude is |11 − 15| = 4 Hz. The reconstructed sine also changes sign.",
  ],
  threshold: [
    "Raise the threshold to 0.8. Under the displayed costs, what is the total cost?",
    10,
    "Only the 0.9 observation triggers an alert. The two misses at 0.31 and 0.7 each cost five. No false alarm occurs.",
  ],
  cosine: [
    "The query has length 1. Set the other vector to length 3 at 60 degrees. What is the dot product?",
    1.5,
    "Multiply the lengths by cos(60°) = 0.5. The dot product is 1 × 3 × 0.5 = 1.5.",
  ],
  attention: [
    "Enable the causal mask. How many entries across all five rows must be zero?",
    10,
    "The first row blocks four keys, then three, two, one and zero. The masked upper triangle has ten entries.",
  ],
  shards: [
    "For 17 records, four ranks and no dropped tail, how many extra index slots are filled by repetition?",
    3,
    "Each rank receives five records. Twenty total slots minus seventeen unique records gives three repeats.",
  ],
  memory: [
    "For 100 million parameters at two bytes each, how many decimal GB are needed for weights, matching gradients and two float32 moments?",
    1.2,
    "Weights and gradients each cost two bytes per parameter. The two moments need eight more. Multiplying twelve by 100 million gives 1.2 billion bytes.",
  ],
  graph: [
    "At x = −2, what is dy/dx?",
    -3,
    "Both product edges contribute −2 and the direct edge adds one.",
  ],
  bigram: [
    "Choose r (index 6) with no smoothing. What percentage goes to a?",
    50,
    "Two of the four occurrences of r are followed by a.",
  ],
  merges: [
    "After four merges, how many tokens remain in “orbital orbit”?",
    5,
    "Both copies of orbit are single tokens. The letters a and l and a space each cost one more.",
  ],
  activation: [
    "At gain one, what is the expected second moment after four layers if it began at one?",
    0.0625,
    "Four halvings give 1/16.",
  ],
  margin: [
    "At full lift, what height does a point at radius 0.5 reach?",
    0.25,
    "The new coordinate is the square of the radius.",
  ],
  cluster: [
    "With the second start at 1, what is the right center after two full iterations?",
    9.75,
    "The second group contains 7, 8, 9 and 15. Their sum is 39.",
  ],
  tree: [
    "Keep the original labels. What is the Gini gain at threshold 3.5?",
    0.3,
    "The root costs 0.5. The left child is pure. The right costs 0.32 weighted by 5/8.",
  ],
  calibrate: [
    "Seven days are wet. What is the minimum Brier score?",
    0.21,
    "At the observed frequency, the squared bias vanishes and the score is 0.7 × 0.3.",
  ],
  patches: [
    "For 2 × 2 patches, how many attention scores are computed per head, including a class token?",
    289,
    "Sixteen patches and one class token produce a 17 × 17 matrix.",
  ],
  memorygate: [
    "With a forget factor of 0.5, what fraction of the original memory survives three steps?",
    0.125,
    "Three successive halvings leave 1/8. The output gate does not appear in this calculation.",
  ],
  contrast: [
    "If all three candidates have equal scores, what is the positive probability? Give a decimal.",
    1 / 3,
    "The three exponentials match, so each receives one third.",
  ],
  neighbors: [
    "Starting at sensor 1, in which round can sensor 4 first receive a nonzero message?",
    3,
    "The shortest path has three edges. A local step can traverse only one edge.",
  ],
  bellman: [
    "With discount 0.5, what is the start value after four sweeps?",
    0.125,
    "The fourth move pays one on entry, so only three powers of the discount appear.",
  ],
  latent: [
    "At μ = 1 and σ = 1, what is the KL divergence to the standard normal, in nats?",
    0.5,
    "At unit variance only half the squared mean remains.",
  ],
  diffusion: [
    "At observation zero, what is the posterior mean?",
    0,
    "The two origins have identical likelihoods. The average of −1 and +1 is zero.",
  ],
  lowrank: [
    "How many parameters are trained at rank three?",
    84,
    "The two matrices use 3 × (12 + 16) entries.",
  ],
};
const letters = ".aimnorv";
const sum = (xs) => xs.reduce((s, x) => s + x, 0);
const mean = (xs) => sum(xs) / xs.length;
const list = (n, f) => Array.from({ length: n }, (_, i) => f(i));
const address = [0, 1, 2, 7, 8, 9, 15];
const palette = ["#194da0", "#b63b1e", "#136a58"];
const ink = "#222828",
  red = palette[1],
  navy = palette[0],
  teal = palette[2];
const sky = "#c3d9fc",
  peach = "#f7c4a6",
  ivory = "#fbfaf6",
  hair = "#c9cdc9";
const round = (n, d = 2) => Number(n.toFixed(d)).toString();
const pct = (p) => round(p * 100, 1) + "%";

export function transition(row, alpha) {
  const counts = list(8, () => 0);
  for (const word of "mira miro mora nori nova niva".split(" ")) {
    const s = "." + word + ".";
    for (let j = 1; j < s.length; j++)
      if (s[j - 1] === letters[row]) counts[letters.indexOf(s[j])]++;
  }
  return counts.map((n) => (n + alpha) / (sum(counts) + 8 * alpha));
}
export function tokenize(steps) {
  let corpus = [..."orbit orbits orbiting coral orbits"];
  const rows = [[..."orbital orbit"]];
  for (let i = 0; i < steps; i++) {
    const pairs = new Map();
    for (let j = 1; j < corpus.length; j++) {
      const k = corpus[j - 1] + "|" + corpus[j];
      pairs.set(k, (pairs.get(k) ?? 0) + 1);
    }
    const [key, frequency] = [...pairs].sort((a, b) => b[1] - a[1])[0];
    if (frequency < 2) break;
    const [a, b] = key.split("|");
    function apply(sequence) {
      const out = [];
      for (let j = 0; j < sequence.length; j++) {
        if (sequence[j] === a && sequence[j + 1] === b) {
          out.push(a + b);
          j++;
        } else out.push(sequence[j]);
      }
      return out;
    }
    corpus = apply(corpus);
    rows.push(apply(rows.at(-1)));
  }
  return rows;
}
export function kmeans(rounds, right) {
  let centers = [0, right];
  const group = (x) =>
    Math.abs(x - centers[0]) <= Math.abs(x - centers[1]) ? 0 : 1;
  const history = [[...centers]];
  for (let i = 0; i < rounds; i++) {
    centers = centers.map((c, j) => {
      const members = address.filter((x) => group(x) === j);
      return members.length ? mean(members) : c;
    });
    history.push([...centers]);
  }
  return {
    centers,
    history,
    groups: address.map(group),
    error: sum(address.map((x) => (x - centers[group(x)]) ** 2)),
  };
}
export function splits(flipped) {
  const y = [flipped, 0, 0, 1, 0, 1, 1, 1];
  const g = (values) => 2 * mean(values) * (1 - mean(values));
  return {
    y,
    gains: list(7, (i) => {
      const n = i + 1;
      return g(y) - (n / 8) * g(y.slice(0, n)) - ((8 - n) / 8) * g(y.slice(n));
    }),
  };
}
export function pulse(steps, loops) {
  const degree = [1, 2, 2, 1].map((n) => n + loops);
  const rows = [[1, 0, 0, 0]];
  for (let r = 0; r < steps; r++)
    rows.push(
      list(4, (i) =>
        sum(
          rows
            .at(-1)
            .map(
              (x, j) =>
                ((i === j ? loops : Math.abs(i - j) === 1 ? 1 : 0) * x) /
                Math.sqrt(degree[i] * degree[j]),
            ),
        ),
      ),
    );
  return rows;
}
export function sweep(steps, discount) {
  let v = list(9, () => 0);
  const adjacent = (i) =>
    v.flatMap((_, j) =>
      j !== 4 &&
      (Math.abs(j - i) === 3 ||
        (Math.floor(i / 3) === Math.floor(j / 3) && Math.abs(i - j) === 1))
        ? [j]
        : [],
    );
  for (let r = 0; r < steps; r++)
    v = v.map((_, i) =>
      [4, 8].includes(i)
        ? 0
        : Math.max(...adjacent(i).map((j) => (j === 8 ? 1 : discount * v[j]))),
    );
  return v;
}

export function drawExperiment(
  id,
  [a, b, d],
  { c, path, dot, txt, rect, grid, series, orange, blue },
) {
  const line = (x, y, u, v, color = ink, w = 1.5) =>
    path(
      [
        [x, y],
        [u, v],
      ],
      color,
      w,
    );
  const label = (text, x, y, color = ink, size = 17) =>
    txt(text, x, y, color, size);
  const box = (x, y, w, h, fill, edge = null) => {
    c.beginPath();
    c.roundRect(x, y, w, h, Math.min(w / 2, h / 2, 7));
    c.fillStyle = fill;
    c.fill();
    if (edge) {
      c.lineWidth = 1.5;
      c.strokeStyle = edge;
      c.stroke();
    }
  };
  const dashed = (draw) => {
    c.save();
    c.setLineDash([6, 5]);
    draw();
    c.restore();
  };
  const arrow = (x, y, u, v, color = ink, w = 1.5) => {
    const r = Math.atan2(v - y, u - x);
    line(x, y, u, v, color, w);
    for (const t of [r + 0.48, r - 0.48])
      line(u, v, u - 9 * Math.cos(t), v - 9 * Math.sin(t), color, w);
  };
  const axes = (y = 288) => {
    line(64, 56, 64, y, hair);
    line(64, y, 600, y, hair);
  };
  const chart = (fn, col, width = 3) =>
    path(
      series(221, (i) => [64 + (536 * i) / 220, fn(i / 220)]),
      col,
      width,
    );
  const marker = (x, y, color = red) => {
    dot(x, y, 9, ivory);
    dot(x, y, 6.5, color);
  };
  const paper = () => {
    c.save();
    c.globalAlpha = 0.65;
    grid();
    c.restore();
  };
  if (id === "graph") {
    paper();
    const r = 39;
    for (const sign of [-1, 1]) {
      c.beginPath();
      c.moveTo(133, 173 + sign * 22);
      c.bezierCurveTo(
        185,
        173 + sign * 130,
        253,
        173 + sign * 130,
        295,
        173 + sign * 22,
      );
      c.strokeStyle = navy;
      c.lineWidth = 2.1;
      c.stroke();
      arrow(287, 173 + sign * 40, 295, 173 + sign * 22, navy, 2);
      label(
        b ? "× " + round(a) : "x",
        211,
        173 + sign * 121,
        b ? red : navy,
        19,
      );
    }
    arrow(371, 173, 506, 173, navy, 2);
    c.beginPath();
    c.moveTo(100, 214);
    c.bezierCurveTo(100, 337, 548, 337, 548, 216);
    c.strokeStyle = navy;
    c.lineWidth = 2;
    c.stroke();
    arrow(545, 234, 548, 215, navy, 2);
    if (b) {
      label("+1", 329, 324, red, 19);
      label("× 1", 434, 148, red);
    }
    for (const [x, s, value] of [
      [100, "x", a],
      [330, "×", a * a],
      [548, "+", a * a + a],
    ]) {
      dot(x, 173, r + 2, navy);
      dot(x, 173, r, x === 100 ? sky : ivory);
      label(s, x, 172, navy, 33);
      label(round(value), x, 110, ink, 19);
    }
    if (b) {
      box(29, 242, 136, 38, peach);
      label("∂y/∂x " + round(2 * a + 1), 97, 261, ink, 17);
    }
    label("y", 611, 174, navy, 21);
    return (
      "x = " +
      a +
      " · y = " +
      round(a * a + a) +
      (b ? " · dy/dx = " + round(2 * a + 1) : " · forward pass")
    );
  }
  if (id === "bigram") {
    const p = transition(a, b);
    for (let j = 0; j < 8; j++) {
      const x = 93 + j * 68,
        h = p[j] * 192;
      box(x - 22, 38, 44, 36, a === j ? navy : "#e4ebf6");
      label(letters[j], x, 55, a === j ? "white" : navy, 22);
      rect(
        x - 21,
        263 - h,
        42,
        h,
        j === p.indexOf(Math.max(...p)) ? orange : blue,
      );
      label(pct(p[j]), x, 244 - h, ink, 15);
      label(letters[j], x, 288, ink, 20);
    }
    line(54, 265, 604, 265, hair);
    label("Next symbol probabilities", 330, 326, navy, 16);
    return (
      "After “" +
      letters[a] +
      "” · P(a) = " +
      pct(p[1]) +
      " · most likely " +
      p.flatMap((v, i) => (v === Math.max(...p) ? [letters[i]] : [])).join(", ")
    );
  }
  if (id === "merges") {
    const rows = tokenize(a);
    rows.forEach((row, j) => {
      const y = 38 + j * 43;
      label(j, 41, y + 16, ink, 16);
      let x = 70;
      for (const s of row) {
        const w = 40 * s.length;
        const merged = s.length > 1;
        box(x, y, w - 4, 33, merged ? navy : "#e2eafb");
        label(
          s.replaceAll(" ", "_"),
          x + w / 2 - 2,
          y + 15,
          merged ? "white" : navy,
          18,
        );
        x += w;
      }
      label(row.length, 620, y + 17, red, 17);
    });
    label(
      "Merge                                      Tokens",
      332,
      329,
      ink,
      16,
    );
    return (
      a +
      " rules · " +
      rows[0].length +
      " bytes → " +
      rows.at(-1).length +
      " tokens"
    );
  }
  if (id === "activation") {
    const min = -16,
      max = 7;
    const Y = (v) => 282 - ((Math.log10(v) - min) / (max - min)) * 212;
    for (const p of [-15, -10, -5, 0, 5]) {
      line(83, Y(10 ** p), 600, Y(10 ** p), hair);
      label("1e" + p, 48, Y(10 ** p), ink, 14);
    }
    for (const [gain, col, y] of [
      [1, navy, 0],
      [Math.SQRT2, teal, 1],
      [a, orange, 2],
    ]) {
      path(
        series(b + 1, (i) => [83 + (517 * i) / b, Y(((gain * gain) / 2) ** i)]),
        col,
        y === 2 ? 4 : 2,
      );
      marker(600, Y(((gain * gain) / 2) ** b), col);
      label(
        ["gain 1", "gain √2", "yours " + a][y],
        150 + 178 * y,
        40,
        y === 2 ? red : col,
        16,
      );
    }
    label("0", 85, 308);
    label("layer", 326, 308);
    label(b, 600, 308);
    return (
      "Layer " +
      b +
      " · gain " +
      a +
      " · expected second moment " +
      (((a * a) / 2) ** b).toExponential(2)
    );
  }

  if (id === "margin") {
    // Orthographic camera. Depth-sort the points above and below the decision surface.
    const rad = (d * Math.PI) / 180;
    const project = (x, y, z) => [
      330 + 170 * (x * Math.cos(rad) - y * Math.sin(rad)),
      220 + 73 * (x * Math.sin(rad) + y * Math.cos(rad)) - 104 * z,
    ];
    for (let i = -4; i <= 4; i++) {
      path([project(-1.1, i * 0.275, 0), project(1.1, i * 0.275, 0)], hair);
      path([project(i * 0.275, -1.1, 0), project(i * 0.275, 1.1, 0)], hair);
    }
    const dots = list(64, (i) => {
      const inner = i < 32,
        r = (inner ? 0.45 : 1) + 0.075 * Math.sin(i * 4.8),
        t = (i * Math.PI) / 16,
        h = b * r * r;
      return {
        p: project(r * Math.cos(t), r * Math.sin(t), h),
        h,
        inner,
        miss: h < a !== inner,
      };
    }).sort((u, v) => u.p[1] - v.p[1]);
    function drawDots(group) {
      for (const { p, inner, miss } of group) {
        if (miss) dot(...p, 9, ink);
        dot(...p, 6.3, "white");
        dot(...p, 4.8, inner ? navy : orange);
      }
    }
    drawDots(dots.filter((o) => o.h < a));
    const floor = (x, y) => project(x, y, a);
    path(
      [floor(-1, -1), floor(1, -1), floor(1, 1), floor(-1, 1)],
      teal,
      1.5,
      "#80d8bc62",
    );
    for (let i = -3; i <= 3; i++) {
      path([floor(-1, i / 4), floor(1, i / 4)], "#136a5830");
      path([floor(i / 4, -1), floor(i / 4, 1)], "#136a5830");
    }
    drawDots(dots.filter((o) => o.h >= a));
    label("z = " + round(b) + " r²", 103, 40, navy);
    label("cut = " + round(a), 555, 40, teal);
    const errors = dots.filter((o) => o.miss).length;
    return (
      "Plane z = " +
      round(a) +
      " · " +
      errors +
      " / 64 errors (black rims) · view " +
      d +
      "°"
    );
  }
  if (id === "cluster") {
    const { centers, history, groups, error } = kmeans(a, b);
    const X = (x) => 66 + 35 * x;
    for (let n = 0; n <= 15; n++) {
      line(X(n), 202, X(n), 214, hair);
      label(n, X(n), 233, ink, 14);
    }
    line(50, 208, 610, 208, ink);
    address.forEach((v, i) => {
      const k = groups[i];
      line(X(v), 195, X(centers[k]), 87 + k * 40, palette[k], 1.5);
      dot(X(v), 195, 8, palette[k]);
    });
    centers.forEach((v, k) => {
      const y = 87 + k * 40;
      box(X(v) - 29, y - 17, 58, 34, palette[k]);
      label(round(v), X(v), y, "white", 15);
      const start = history[0][k];
      const h = 280 + k * 32;
      label(k ? "B" : "A", 32, h, palette[k]);
      if (start !== v) arrow(X(start), h, X(v), h, palette[k], 2.5);
      history.forEach((pos) => dot(X(pos[k]), h, 4, palette[k]));
    });
    label("Assigned addresses", 333, 41, ink, 17);
    return (
      "Step " +
      a +
      " · centers " +
      centers.map((x) => round(x)).join(" and ") +
      " · squared cost " +
      round(error)
    );
  }
  if (id === "tree") {
    const { y, gains } = splits(b),
      x = 95 + (a - 0.5) * 67;
    y.forEach((value, j) => {
      const cx = 95 + 67 * j;
      box(cx - 24, 55, 48, 48, palette[value]);
      label(value, cx, 80, "white", 20);
      label(j + 1, cx, 124, ink, 15);
    });
    dashed(() => line(x, 35, x, 290, ink, 2));
    gains.forEach((gain, j) => {
      const h = gain * 305,
        cx = 128.5 + j * 67;
      rect(cx - 21, 286 - h, 42, h, a === j + 1 ? teal : "#b3c7ea");
      label(round(gain, 3), cx, 269 - h, ink, 15);
      label(j + 1.5, cx, 306, a === j + 1 ? teal : ink, 16);
    });
    line(69, 286, 591, 286, hair);
    return (
      "Cut at " +
      (a + 0.5) +
      " · Gini gain " +
      round(gains[a - 1], 4) +
      " · best " +
      round(Math.max(...gains), 4)
    );
  }
  if (id === "calibrate") {
    const p = b / 10,
      loss = (x) => p * (1 - x) ** 2 + (1 - p) * x * x;
    const X = (v) => 64 + 536 * v,
      Y = (v) => 288 - 203 * v;
    for (let j = 0; j < 10; j++) {
      const x = 132 + 44 * j;
      box(x - 16, 32, 32, 28, j < b ? navy : "#e8e6df");
      label(j < b ? "1" : "0", x, 46, j < b ? "white" : ink, 15);
    }
    axes();
    chart((v) => Y(loss(v)), navy, 3);
    for (const v of [0, 0.25, 0.5, 0.75, 1]) label(pct(v), X(v), 310, ink, 15);
    dashed(() => line(X(a), Y(loss(a)), X(a), 287, red, 2));
    marker(X(p), Y(loss(p)), teal);
    marker(X(a), Y(loss(a)), orange);
    label("Best " + pct(p), X(p), Y(loss(p)) + 26, teal, 15);
    return (
      "Forecast " +
      pct(a) +
      " · Brier " +
      round(loss(a), 4) +
      " · minimum " +
      round(loss(p), 4)
    );
  }
  if (id === "patches") {
    const bits = [
      "00111100",
      "01100110",
      "01000010",
      "00000110",
      "00001100",
      "00011000",
      "00110000",
      "01111110",
    ];
    const size = 2 ** a,
      side = 8 / size,
      total = side ** 2;
    const index = Math.floor(b / 8 / size) * side + Math.floor((b % 8) / size);
    for (let i = 0; i < 8; i++)
      for (let j = 0; j < 8; j++) {
        const inside =
          Math.floor(i / size) * side + Math.floor(j / size) === index;
        const fill =
          bits[i][j] === "1"
            ? inside
              ? red
              : navy
            : inside
              ? peach
              : "#dfebfb";
        rect(66 + j * 30, 59 + i * 30, 29, 29, fill);
      }
    for (let j = 0; j <= side; j++) {
      const v = j * 30 * size;
      line(65 + v, 58, 65 + v, 298, ink, 1.5);
      line(65, 58 + v, 305, 58 + v, ink, 1.5);
    }
    c.strokeStyle = red;
    c.lineWidth = 3;
    c.strokeRect(
      65 + (index % side) * size * 30,
      58 + Math.floor(index / side) * size * 30,
      size * 30,
      size * 30,
    );
    dot(80 + (b % 8) * 30, 73 + Math.floor(b / 8) * 30, 5, "white");
    arrow(325, 178, 382, 178, ink, 2);
    const dim = 191 / side;
    box(406, 39, 191, 33, teal);
    label("Class token", 501, 56, "white", 16);
    for (let n = 0; n < total; n++) {
      const x = 406 + (n % side) * dim,
        y = 85 + Math.floor(n / side) * dim;
      box(x, y, dim - 3, dim - 3, n === index ? red : sky);
      label(
        n + 1,
        x + (dim - 3) / 2,
        y + (dim - 3) / 2,
        n === index ? "white" : navy,
        side === 8 ? 12 : 18,
      );
    }
    label("Image", 185, 325);
    label("Patch order", 500, 306);
    return (
      size +
      " × " +
      size +
      " patches · " +
      (total + 1) +
      " tokens · " +
      (total + 1) ** 2 +
      " attention scores · slot " +
      (index + 1)
    );
  }
  if (id === "memorygate") {
    const v = a ** d,
      h = b * Math.tanh(v);
    const Y = (x) => 288 - 202 * x,
      X = (i) => 64 + (536 * i) / 30;
    for (const y of [0, 0.5, 1]) {
      line(64, Y(y), 600, Y(y), hair);
      label(y, 42, Y(y), ink, 15);
    }
    for (const [fn, col, str, j] of [
      [(v) => v, navy, "Memory", 0],
      [(v) => b * Math.tanh(v), red, "Visible state", 1],
    ]) {
      const points = series(31, (i) => [X(i), Y(fn(a ** i))]);
      path(points, col, 2.5);
      points.forEach((p) => dot(...p, 2.8, col));
      marker(...points[d], col);
      label(str, 215 + j * 210, 43, col, 18);
    }
    dashed(() => line(X(d), 65, X(d), 288, ink));
    label("step " + d, Math.max(71, Math.min(X(d), 589)), 314);
    return (
      "f = " +
      round(a) +
      " · memory " +
      round(v, 4) +
      " · hidden " +
      round(h, 4)
    );
  }
  if (id === "contrast") {
    const ang = [a, -64, -147].map((t) => (t * Math.PI) / 180);
    const scores = ang.map((v) => Math.exp(Math.cos(v) / b));
    const probs = scores.map((v) => v / sum(scores));
    const point = (t) => [190 + 116 * Math.cos(t), 184 - 116 * Math.sin(t)];
    path(
      series(121, (i) => point((2 * Math.PI * i) / 120)),
      hair,
      1.6,
    );
    line(56, 184, 324, 184, hair);
    line(190, 50, 190, 318, hair);
    arrow(190, 184, 306, 184, ink, 3);
    label("q", 324, 184, ink, 17);
    const colors = [red, navy, teal];
    for (let i = 2; i >= 0; i--) {
      const [x, y] = point(ang[i]),
        col = colors[i];
      line(190, 184, x, y, col, 2.5);
      marker(x, y, col);
      label(
        ["+", "A", "B"][i],
        x + (x - 190) * 0.15,
        y + (y - 184) * 0.15 - 5,
        col,
        17,
      );
      const yy = 100 + 86 * i;
      label(["Pair", "A", "B"][i], 406, yy, col, 17);
      rect(440, yy - 10, 169, 20, "#ebe9e4");
      rect(440, yy - 10, 169 * probs[i], 20, col);
      label(pct(probs[i]), 473, yy - 29, col, 15);
    }
    return (
      "Pair " +
      a +
      "° · P(match) " +
      pct(probs[0]) +
      " · loss " +
      round(-Math.log(probs[0]), 3)
    );
  }

  if (id === "neighbors") {
    const rows = pulse(a, b);
    const x = (i) => 110 + 146 * i,
      y = 106;
    for (let i = 0; i < 3; i++) line(x(i), y, x(i + 1), y, hair, 5);
    rows.at(-1).forEach((value, i) => {
      const color = i === 0 ? red : navy;
      if (b) {
        const ring = series(41, (j) => [
          x(i) + Math.cos((j * Math.PI) / 20) * 18,
          69 + Math.sin((j * Math.PI) / 20) * 18,
        ]);
        path(ring, color, 1.6);
      }
      dot(x(i), y, 35, color);
      dot(x(i), y, 33, ivory);
      dot(x(i), y, 32 * Math.sqrt(value), i === 0 ? peach : sky);
      label(i + 1, x(i), y, ink, 18);
      label(value.toFixed(3), x(i), 159, color, 17);
    });
    rows.forEach((row, t) => {
      label(t, 45, 199 + t * 15, ink, 13);
      row.forEach((v, i) => {
        rect(x(i) - 55, 193 + t * 15, 110, 12, "#e9e9e5");
        rect(x(i) - 55, 193 + t * 15, v * 110, 12, i === 0 ? orange : blue);
      });
    });
    return (
      "Step " +
      a +
      " · sensors 1–4 · " +
      rows
        .at(-1)
        .map((n) => n.toFixed(3))
        .join(" / ")
    );
  }
  if (id === "bellman") {
    const values = sweep(a, b);
    for (let i = 0; i < 9; i++) {
      const x = 63 + 95 * (i % 3),
        y = 44 + 88 * Math.floor(i / 3),
        v = values[i];
      box(
        x,
        y,
        88,
        81,
        i === 4
          ? ink
          : i === 8
            ? teal
            : v
              ? "rgba(36,87,175," + (0.15 + 0.85 * v) + ")"
              : "#ebeae5",
      );
      if (i === 8) {
        line(x + 34, y + 21, x + 34, y + 63, ivory, 2);
        path(
          [
            [x + 34, y + 21],
            [x + 64, y + 31],
            [x + 34, y + 40],
          ],
          ivory,
          1,
          ivory,
        );
      } else if (i === 4) {
        for (let j = 0; j < 5; j++)
          line(x + 18 + 10 * j, y + 55, x + 32 + 10 * j, y + 24, "#828783", 2);
      } else {
        label(
          v ? round(v, 3) : "0",
          x + 44,
          y + 43,
          v > 0.56 ? "white" : ink,
          17,
        );
        if (i === 0)
          label("START", x + 44, y + 15, v > 0.56 ? "white" : ink, 12);
      }
    }
    label("Sweep " + a, 484, 88, ink, 24);
    label("Discount " + b, 484, 130, navy, 18);
    line(398, 166, 571, 166, hair);
    label("Start value", 484, 206, red, 18);
    label(round(values[0], 4), 484, 253, red, 30);
    return (
      "Sweep " +
      a +
      " · start " +
      round(values[0], 4) +
      " · " +
      values.filter((v) => v > 0).length +
      " positive cells"
    );
  }
  if (id === "latent") {
    const kl = 0.5 * (a * a + b * b - 1 - 2 * Math.log(b));
    const X = (x) => 64 + (536 * (x + 5)) / 10;
    const Y = (x, mu, s) =>
      278 - (181 * Math.exp(-0.5 * ((x - mu) / s) ** 2) * Math.min(1, b)) / s;
    axes(278);
    chart((t) => Y(10 * t - 5, 0, 1), navy);
    chart((t) => Y(10 * t - 5, a, b), orange);
    label("Prior", 232, 49, navy);
    label("Encoder", 419, 49, red);
    for (let j = -4; j <= 4; j++) label(j, X(j), 302, ink, 14);
    // Deterministic Box–Muller draws keep a given epsilon fixed as the controls move.
    for (let i = 1; i <= 70; i++) {
      const z =
        Math.sqrt(-2 * Math.log((((i * 23) % 71) + 0.5) / 71)) *
        Math.cos(i * 2.4);
      const x = X(a + b * z);
      if (x >= 64 && x <= 600) dot(x, 320 + 4 * (i % 4), 2, red);
    }
    dashed(() => line(X(a), Y(a, a, b), X(a), 278, red));
    return (
      "μ " + round(a) + " · σ " + round(b) + " · KL " + round(kl, 4) + " nats"
    );
  }
  if (id === "diffusion") {
    const variance = 1 - a * a,
      estimate = Math.tanh((a * b) / variance);
    const X = (x) => 64 + (536 * (x + 3)) / 6;
    const height = (x, sign) =>
      Math.exp((-0.5 * (x - a * sign) ** 2) / variance);
    axes(274);
    for (const sign of [-1, 1]) {
      const line = series(251, (i) => {
        const x = (i * 6) / 250 - 3;
        return [X(x), 274 - 167 * height(x, sign)];
      });
      const color = sign < 0 ? navy : red;
      path(
        [[64, 274], ...line, [600, 274]],
        color,
        2.1,
        sign < 0 ? "#1953ad38" : "#ed4a1c38",
      );
      marker(X(b), 274 - 167 * height(b, sign), color);
      label(
        (sign < 0 ? "−1" : " +1") + " origin",
        330 + sign * 133,
        51,
        color,
        18,
      );
    }
    dashed(() => line(X(b), 87, X(b), 275, ink, 2));
    for (let j = -3; j <= 3; j++) label(j, X(j), 300, ink, 15);
    label("y = " + round(b), X(b), 77, ink, 15);
    return (
      "a = " +
      round(a) +
      " · P(+1 | y) " +
      pct((estimate + 1) / 2) +
      " · estimate " +
      round(estimate, 4)
    );
  }
  if (id === "lowrank") {
    const rot = (b * Math.PI) / 180,
      s = Math.sin(rot);
    const matrix = (x, y, cols, rows, color, accent, angle = 0) => {
      const pos = (i, j) => [
        x + (i - cols / 2) * (12 - 2 * Math.abs(angle)),
        y + (j - rows / 2) * 12 + (i - cols / 2) * angle * 6,
      ];
      path(
        [pos(0, 0), pos(cols, 0), pos(cols, rows), pos(0, rows)],
        accent,
        1.5,
        color,
      );
      for (let i = 1; i < cols; i++)
        path([pos(i, 0), pos(i, rows)], accent, 0.9);
      for (let j = 1; j < rows; j++)
        path([pos(0, j), pos(cols, j)], accent, 0.9);
    };
    matrix(121, 172, a, 12, peach, red, s);
    matrix(334, 172, 16, a, sky, navy, s);
    matrix(545, 172, 16, 12, "#d3ebe2", teal, -s);
    label("×", 210, 172, ink, 24);
    label("=", 439, 172, ink, 24);
    for (const [x, t, col] of [
      [121, "B  12×" + a, red],
      [334, "A  " + a + "×16", navy],
      [545, "ΔW  12×16", teal],
    ])
      label(t, x, 314, col, 17);
    return (
      "Rank ≤ " +
      a +
      " · " +
      28 * a +
      " trainable vs 192 full · " +
      pct((28 * a) / 192) +
      " · view " +
      b +
      "°"
    );
  }
  throw Error("Missing experiment " + id);
}
