import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import {
  unpack,
  softmax,
  gelu,
  classify,
  shiftPixels,
  decoder,
  nextProbabilities,
  drawToken,
} from "../docs/inference.js";

const root = process.argv[2] || "docs";
const fixture = process.argv[2] || "tests";
const json = async (file) => JSON.parse(await readFile(file, "utf8"));
const reference = await json(fixture + "/model-reference.json");
async function readModel(id) {
  const path = root + "/models/" + id;
  const data = await readFile(path + ".bin");
  const bytes = data.buffer.slice(
    data.byteOffset,
    data.byteOffset + data.byteLength,
  );
  const metadata = await json(path + ".json");
  assert.throws(() => unpack(metadata, bytes.slice(0, -4)), /layout/);
  return unpack(metadata, bytes);
}
let worst = 0,
  count = 0;
function close(actual, expected, tolerance = 0.00005) {
  assert.equal(actual.length, expected.length);
  for (let i = 0; i < actual.length; i++) {
    const error = Math.abs(actual[i] - expected[i]);
    assert(
      error < tolerance,
      `at ${i}, ${actual[i]} vs ${expected[i]} (error ${error})`,
    );
    count++;
    worst = Math.max(worst, error);
  }
}
const top = (p) => p.indexOf(Math.max(...p));
close(softmax([99999, 99999]), [0.5, 0.5], 1e-10);
close(
  [-10, -1, 0, 1, 10].map(gelu),
  [0, -0.15865525393145707, 0, 0.8413447460685429, 10],
  1e-12,
);
assert.equal(drawToken([0, 0.3, 0.7], 0), 1);
assert.equal(drawToken([0, 0.3, 0.7], 0.3), 2);
assert.throws(() => drawToken([1], 1), /uniform/);
assert.throws(() => nextProbabilities([1, 2], 0), /positive/);

const digits = await json(root + "/digit-study.json");
const cnn = await readModel("digits");
let classifications = 0;
for (const row of digits.rows) {
  const name = row.seed + "." + (row.augmented ? "augmented" : "original");
  const target = reference.digits[name];
  const logits = [];
  for (const [k, dx] of digits.offsets.entries())
    for (const [i, image] of digits.images.entries()) {
      const pixels = image.flat().map((value) => value / 16);
      const result = classify(cnn, name, shiftPixels(pixels, dx));
      if (dx === 0 && i === 0)
        close(result.first.maps.subarray(0, 64), target.feature);
      assert.equal(result.first.maps.length, 6 * 8 * 8);
      assert.equal(result.second.maps.length, 16 * 4 * 4);
      assert.equal(top(result.p), row.predictions[k][i]);
      classifications++;
      logits.push(...result.logits);
    }
  close(logits, target.logits);
}
const dot = new Array(64).fill(0);
dot[7] = 1;
assert.equal(Math.max(...shiftPixels(dot, 1)), 0);
assert.equal(shiftPixels(dot, 0, 1)[15], 1);

const language = await json(root + "/character-study.json");
const model = await readModel("language");
assert.equal(
  Object.values(model.params).reduce((sum, a) => sum + a.length, 0),
  language.parameters,
);
for (const [n, s] of language.completions.entries()) {
  const net = decoder(model, s.prompt);
  close(net.logits, reference.language.logits[n]);
  if (n === 0) {
    for (const [b, block] of net.attention.at(-1).entries()) {
      close(
        block.flatMap((head) => Array.from(head)),
        reference.language.attention[b],
        1e-5,
      );
    }
  }
  let result = "";
  for (let step = 0; step < 18; step++) {
    const p = nextProbabilities(net.logits);
    assert.equal(p[0] + p[1], 0);
    const c = model.alphabet[top(p)];
    if (c === "\n") break;
    result += c;
    net.append(c);
    if (step === 17) result += "…";
  }
  assert.equal(result, s.generated);
  for (const [t, blocks] of net.attention.entries())
    for (const block of blocks)
      for (const head of block) {
        assert.equal(head.length, t + 1);
        assert(Math.abs(head.reduce((x, y) => x + y, 0) - 1) < 1e-12);
      }
}
assert.throws(() => decoder(model, "@"), /outside/);
assert.throws(() => decoder(model, "a".repeat(model.context)), /outside/);
const a = decoder(model, "by the ");
const b = decoder(model, "by the ");
const frozen = a.logits.slice();
a.append("g");
b.append("g");
close(a.logits, b.logits, 1e-10);
assert(Math.abs(frozen[3] - a.logits[3]) > 0.00001);
assert(
  Math.max(...nextProbabilities(a.logits, 0.5)) >
    Math.max(...nextProbabilities(a.logits, 2)),
);
console.log(
  `${classifications} digit predictions and ${language.completions.length} greedy completions match Python. ${count} numeric comparisons, max absolute error ${worst.toExponential(2)}.`,
);
