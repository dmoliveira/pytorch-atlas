// Two forward passes in plain JavaScript. Layer numbers and parameter names
// match the PyTorch modules in examples/. See examples/export_models.py for
// the float32 files and tests/models.js for comparisons with Python.
export function unpack(metadata, bytes) {
  if (metadata.format !== "float32-le-v1" || bytes.byteLength % 4)
    throw Error("Unexpected model format");
  const source = new DataView(bytes);
  const values = Float32Array.from({ length: bytes.byteLength / 4 }, (_, i) =>
    source.getFloat32(4 * i, true),
  );
  const params = Object.create(null);
  let used = 0;
  for (const [key, [offset, shape]] of Object.entries(metadata.tensors)) {
    const count = shape.reduce((a, b) => a * b, 1);
    if (offset !== used || count < 1 || offset + count > values.length)
      throw Error("Invalid tensor layout");
    params[key] = values.subarray(offset, offset + count);
    used += count;
  }
  if (used !== values.length || !values.every(Number.isFinite))
    throw Error("Invalid model data");
  return { ...metadata, params };
}

export async function loadModel(name) {
  const base = "models/" + name;
  const [meta, weights] = await Promise.all([
    fetch(base + ".json"),
    fetch(base + ".bin"),
  ]);
  if (!meta.ok || !weights.ok) throw Error("Cannot load model");
  return unpack(await meta.json(), await weights.arrayBuffer());
}

export function softmax(scores) {
  const top = Math.max(...scores);
  const p = Float64Array.from(scores, (x) => Math.exp(x - top));
  const sum = p.reduce((a, b) => a + b, 0);
  return p.map((x) => x / sum);
}

function linear(x, params, key) {
  const w = params[key + ".weight"],
    b = params[key + ".bias"];
  // PyTorch stores one [in_features] row for each output unit.
  const y = new Float64Array(b);
  for (let i = 0; i < y.length; i++) {
    const start = i * x.length;
    for (let j = 0; j < x.length; j++) y[i] += w[start + j] * x[j];
  }
  return y;
}

// The two image stages each use same-size 3 x 3 cross-correlation, tanh
// and non-overlapping 2 x 2 average pooling. Channels are contiguous.
function convolve(x, side, params, key) {
  const filters = params[key + ".weight"],
    b = params[key + ".bias"];
  const area = side * side,
    inputs = x.length / area;
  const maps = new Float64Array(area * b.length);
  for (let out = 0; out < b.length; out++) {
    for (let y = 0; y < side; y++)
      for (let col = 0; col < side; col++) {
        let value = b[out];
        for (let c = 0; c < inputs; c++)
          for (let dy = -1; dy <= 1; dy++)
            for (let dx = -1; dx <= 1; dx++) {
              const yy = y + dy,
                xx = col + dx;
              if (yy < 0 || yy >= side || xx < 0 || xx >= side) continue; // zero padding
              const k = (out * inputs + c) * 9 + (dy + 1) * 3 + dx + 1;
              value += x[c * area + yy * side + xx] * filters[k];
            }
        maps[out * area + y * side + col] = Math.tanh(value);
      }
  }
  const pool = new Float64Array(maps.length / 4);
  let n = 0;
  for (let c = 0; c < b.length; c++)
    for (let y = 0; y < side; y += 2)
      for (let x = 0; x < side; x += 2) {
        const i = c * area + y * side + x;
        pool[n++] =
          (maps[i] + maps[i + 1] + maps[i + side] + maps[i + side + 1]) / 4;
      }
  return { maps, pool };
}

export function shiftPixels(pixels, dx, dy = 0) {
  return Float64Array.from({ length: 64 }, (_, i) => {
    const x = (i % 8) - dx,
      y = (i >> 3) - dy;
    return x >= 0 && x < 8 && y >= 0 && y < 8 ? pixels[8 * y + x] : 0;
  });
}

export function classify(model, key, pixels) {
  if (pixels.length !== 64 || !model.params[key + ".0.weight"])
    throw Error("Expected a named CNN and 8 × 8 pixels");
  const first = convolve(pixels, 8, model.params, key + ".0");
  const second = convolve(first.pool, 4, model.params, key + ".3");
  const hidden = linear(second.pool, model.params, key + ".7").map(Math.tanh);
  const logits = linear(hidden, model.params, key + ".9");
  return { first, second, logits, p: softmax(logits) };
}

// GPT. LayerNorm uses the population variance and epsilon 1e-5.
function norm(x, params, key) {
  const w = params[key + ".weight"],
    b = params[key + ".bias"];
  const mean = x.reduce((a, b) => a + b, 0) / x.length;
  const variance = x.reduce((a, v) => a + (v - mean) ** 2, 0) / x.length;
  const scale = 1 / Math.sqrt(variance + 1e-5);
  return x.map((v, i) => (v - mean) * scale * w[i] + b[i]);
}

// GELU(x) = x Φ(x). Evaluate Φ about zero using a series whose terms have
// the same sign. For |x| >= 8 the omitted normal tail is below 7e-16.
export function gelu(x) {
  if (Math.abs(x) >= 8) return Math.max(0, x);
  let term = x,
    sum = x;
  for (let d = 3; d < 257; d += 2) {
    term *= (x * x) / d;
    sum += term;
    if (Math.abs(term) <= Math.abs(sum) * 1e-15) break;
  }
  return x * (0.5 + (sum * Math.exp((-x * x) / 2)) / Math.sqrt(2 * Math.PI));
}

function block(x, m, index, cache) {
  const { width, heads, params } = m;
  const name = `blocks.${index}.`;
  const qkv = linear(norm(x, params, name + "norm1"), params, name + "qkv");
  // Only keys and values up to this position exist. Future tokens cannot
  // enter the softmax. Earlier keys and values never need recomputation.
  cache.push({ k: qkv.subarray(width, 2 * width), v: qkv.subarray(2 * width) });
  const size = width / heads;
  const headsAtPosition = [],
    messages = new Float64Array(width);
  for (let h = 0; h < heads; h++) {
    const start = h * size;
    const scores = cache.map(({ k }) => {
      let dot = 0;
      for (let j = start; j < start + size; j++) dot += qkv[j] * k[j];
      return dot / Math.sqrt(size);
    });
    const weights = softmax(scores);
    headsAtPosition.push(weights);
    for (let t = 0; t < cache.length; t++)
      for (let j = start; j < start + size; j++)
        messages[j] += weights[t] * cache[t].v[j];
  }
  const residual = linear(messages, params, name + "mix").map(
    (v, i) => v + x[i],
  );
  const hidden = linear(
    norm(residual, params, name + "norm2"),
    params,
    name + "ff.0",
  ).map(gelu);
  const output = linear(hidden, params, name + "ff.2").map(
    (v, i) => v + residual[i],
  );
  return { output, headsAtPosition };
}

export function decoder(model, prompt = "") {
  const { width, alphabet, context, depth, params } = model;
  const cache = Array.from({ length: depth }, () => []);
  const tokens = [],
    attention = [];
  let logits;
  function append(c) {
    const token = alphabet.indexOf(c),
      pos = tokens.length;
    if (c.length !== 1 || token < 0 || pos >= context)
      throw Error("Token or position outside model vocabulary");
    tokens.push(c);
    let x = Float64Array.from(
      { length: width },
      (_, i) =>
        params["tokens.weight"][token * width + i] +
        params["positions.weight"][pos * width + i],
    );
    const rows = [];
    for (let i = 0; i < depth; i++) {
      const { output, headsAtPosition } = block(x, model, i, cache[i]);
      x = output;
      rows.push(headsAtPosition);
    }
    attention.push(rows);
    logits = linear(norm(x, params, "readout.0"), params, "readout.1");
  }
  append(alphabet[1]); // start-of-line marker
  for (const c of prompt) append(c);
  return {
    append,
    tokens,
    attention,
    get logits() {
      return logits;
    },
  };
}

export function nextProbabilities(logits, temperature = 1) {
  if (!(temperature > 0)) throw Error("Temperature must be positive");
  // The start token and padding are excluded, as in Python's complete().
  return softmax(
    Float64Array.from(logits, (v, i) => (i < 2 ? -Infinity : v / temperature)),
  );
}

// One categorical draw. Passing the uniform variate explicitly makes a
// classroom run repeatable and permits deterministic tests of the intervals.
export function drawToken(p, u) {
  if (!(u >= 0 && u < 1)) throw Error("Expected a uniform draw in [0, 1)");
  let total = 0;
  for (let i = 0; i < p.length; i++) {
    total += p[i];
    if (u < total) return i;
  }
  return p.findLastIndex((x) => x > 0);
}
