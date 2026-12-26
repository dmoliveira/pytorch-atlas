import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import {
  Trainer,
  datasets,
  sizes,
  rates,
  penalties,
  sigmoid,
} from "../docs/training.js";
const read = async (path) => JSON.parse(await readFile(path, "utf8"));
const dir = process.argv[2];
const bundle = await read((dir || "docs") + "/surfaces.json");
const records = await read((dir || "tests") + "/surface-reference.json");
assert.equal(
  new Set(records.map((r) => r.name + "." + r.width)).size,
  Object.keys(datasets).length * sizes.length,
);
let comparisons = 0,
  max = 0;
function close(observed, expected, limit = 1e-8) {
  const diff = Math.abs(observed - expected);
  assert(diff < limit, `${observed} vs ${expected}, difference ${diff}`);
  max = Math.max(max, diff);
  comparisons++;
}

for (const { name, width, history } of records) {
  const net = new Trainer(bundle, name, width);
  const { train, validation } = net.points;
  assert.equal(train.length, 256);
  assert.equal(validation.length, 128);
  assert.equal(net.weights.length, width ? 4 * width + 1 : 3);
  assert.equal(history.at(-1).step, 500);
  for (const expected of history) {
    while (net.step < expected.step) net.update();
    const actual = net.metrics();
    for (const phase of ["train", "validation"]) {
      close(actual[phase].loss, expected[phase].loss);
      assert.equal(actual[phase].hits, expected[phase].hits);
    }
    net.weights.forEach((w, i) => close(w, expected.weights[i]));
  }
}
console.log(
  `${records.length} training runs matched PyTorch through 500 steps, ${comparisons} numeric checks, maximum error ${max.toExponential(2)}.`,
);

// Independent derivative checks and stress cases across the UI settings.
for (const width of sizes) {
  const net = new Trainer(bundle, "xor", width);
  const derivative = net.backward().slice(),
    epsilon = 1e-5;
  const loss = () => net.evaluate(net.points.train).loss;
  for (let i = 0; i < net.weights.length; i++) {
    const x = net.weights[i];
    net.weights[i] = x + epsilon;
    const plus = loss();
    net.weights[i] = x - epsilon;
    const minus = loss();
    net.weights[i] = x;
    close(derivative[i], (plus - minus) / (2 * epsilon), 1e-7);
  }
  const untouched = new Trainer(bundle, "xor", width);
  net.points = { ...net.points, validation: [] };
  net.update();
  untouched.update();
  assert.deepEqual(net.weights, untouched.weights);
}
for (const rate of rates)
  for (const decay of penalties) {
    const net = new Trainer(bundle, "spirals", 32, rate, decay);
    for (let t = 0; t < 500; t++) net.update();
    assert(Number.isFinite(net.metrics().validation.loss));
    assert(Number.isFinite(sigmoid(net.logit(2, -2))));
  }
console.log(
  "Every gradient matched finite differences. Validation samples have no role in updates.",
);
