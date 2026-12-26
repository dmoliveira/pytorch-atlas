import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { demos, draw } from "../docs/playground.js";
import {
  challenges,
  transition,
  tokenize,
  kmeans,
  splits,
  sweep,
  pulse,
} from "../docs/experiments.js";

const course = JSON.parse(await readFile("docs/course.json", "utf8"));
const all = course.flatMap((m) => m.lessons.map((l) => l.id));
for (const m of course) {
  assert(m.demo in demos, m.demo);
  if (m.guide)
    assert(
      m.lessons.find((l) => l.id === demos[m.demo][1]),
      m.title,
    );
}
assert.deepEqual(Object.keys(challenges), Object.keys(demos));
for (const [key, [question, answer, explanation]] of Object.entries(
  challenges,
)) {
  assert(
    question.length > 15 && explanation.length > 15 && Number.isFinite(answer),
    key,
  );
}
assert.deepEqual(
  Object.values(challenges)
    .slice(0, 10)
    .map(([, a]) => a),
  [-0.45, 192, 2.25, 12, 4, 10, 1.5, 10, 3, 1.2],
);
assert.deepEqual(transition(6, 0), [0, 0.5, 0.25, 0, 0, 0.25, 0, 0]);
for (let row = 0; row < 8; row++)
  for (const count of [0, 0.5, 3])
    assert(
      Math.abs(transition(row, count).reduce((s, x) => s + x, 0) - 1) < 1e-8,
    );
assert.deepEqual(
  tokenize(6).map((row) => row.length),
  [13, 11, 9, 7, 5, 4, 4],
);
for (const row of tokenize(6)) assert.equal(row.join(""), "orbital orbit");
assert.deepEqual(kmeans(2, 1).centers, [1, 9.75]);
for (let x = 1; x <= 15; x++)
  for (let i = 1; i <= 5; i++)
    assert(kmeans(i, x).error <= kmeans(i - 1, x).error + 1e-8);
assert(Math.abs(Math.max(...splits(0).gains) - 0.3) < 1e-8);
assert(Math.abs(Math.max(...splits(1).gains) - 0.16875) < 1e-8);
assert.equal(sweep(3, 0.9)[0], 0);
assert.equal(sweep(4, 0.9)[0], 0.9 ** 3);
assert(Math.abs(pulse(3, 1)[3][3] - 1 / 18) < 1e-8);
assert.equal(pulse(4, 0)[4][3], 0);

// Exercise every drawing command at all parameter corners, even without Chromium.
let draws = 0;
for (const [id, [name, slug, , fields]] of Object.entries(demos)) {
  assert(all.includes(slug), slug);
  const ctx = new Proxy(
    { canvas: { width: 1320, height: 720 } },
    {
      get(obj, prop) {
        if (prop in obj) return obj[prop];
        return (...args) => {
          for (const x of args)
            if (typeof x === "number")
              assert(Number.isFinite(x), id + " " + prop);
        };
      },
    },
  );
  const render = (args) => {
    const output = draw(ctx, id, args);
    draws++;
    assert(output && !/NaN|undefined|Infinity/.test(output), id + " " + args);
    return output;
  };
  const args = fields.map((f) => f[4]);
  const start = render(args);
  assert.notEqual(start, render([fields[0][2], ...args.slice(1)]), name);
  for (let i = 0; i < 2 ** fields.length; i++)
    render(fields.map((f, j) => f[1 + ((i >> j) & 1)]));
}
console.log(draws, "drawings and numerical cross-checks passed");
