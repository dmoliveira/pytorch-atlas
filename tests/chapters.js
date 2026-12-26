import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { gradeQuantity, spokenPart, searchableText } from "../docs/chapters.js";

const course = JSON.parse(await readFile("docs/course.json", "utf8"));
const chapters = Object.fromEntries(
  course.flatMap((m) => m.lessons.map((l) => [l.id, l.chapter])),
);
for (const [id, chapter] of Object.entries(chapters)) {
  const check = chapter.worked;
  assert(gradeQuantity(check.answer, check), id);
  assert.equal(
    gradeQuantity(String(Number(check.answer) + 1), check),
    false,
    id,
  );
  assert(spokenPart(check).every((s) => !s.startsWith("|")));
  assert(searchableText(chapter).includes(chapter.experiment.title));
}
for (const [id, answer] of [
  ["shapes", " 42 / 2 "],
  ["bigrams", "1/9"],
  ["contrastive", "0.1111111"],
  ["metrics", "20/28"],
  ["gradcam", "−1/12"],
  ["bagging", "81/256"],
  ["descent", "−.25"],
  ["posterior", "0,7"],
  ["int8", "1e-2"],
  ["stability", "-0"],
])
  assert(gradeQuantity(answer, chapters[id].worked), id);
for (const input of [
  "",
  "/",
  "1e-500",
  "NaN",
  "Infinity",
  "0x15",
  "12 ms",
  "2x",
  "1.5.4",
  "21/0",
  "3/1/4",
  "1+1",
  "0/0",
  "",
]) {
  assert.equal(gradeQuantity(input, chapters.stability.worked), null, input);
}
assert.equal(gradeQuantity("0.1119", chapters.bigrams.worked), false);
assert.equal(gradeQuantity("0.74", chapters.posterior.worked), false);
console.log(
  "Every lesson accepts its key, rejects a wrong value and handles fractions, signs and explicit rounding.",
);
