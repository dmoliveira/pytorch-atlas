import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { normalize, lessonSearch } from "../docs/search.js";
import { gradeQuantity, spokenPart } from "../docs/chapters.js";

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
  const narration = spokenPart(check);
  assert(narration.every((s) => !s.startsWith("|")));
  assert(narration.includes("Table."));
  assert(!narration.includes(check.hint));
  const rows = check.text.split("\n").filter((line) => line.startsWith("|"));
  const first = narration.indexOf("Table.") + 1;
  for (const [row, line] of rows.slice(2).entries()) {
    for (const cell of line.slice(1, -1).split("|")) {
      assert(
        narration[first + row].includes(cell.trim().replaceAll("`", "")),
        id,
      );
    }
  }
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

const lessons = course.flatMap((m, i) => m.lessons.map((l) => ({ ...l, i })));
const find = lessonSearch(lessons, course);
for (const lesson of lessons) {
  const entries = {
    ...lesson.chapter,
    figure: lesson.figure,
    debug: lesson.repair,
    workshop: lesson.workshop,
    apply: lesson.application,
    lab: { title: lesson.file },
    quiz: { title: lesson.question },
  };
  for (const [id, section] of Object.entries(entries)) {
    const first = find(normalize(section.title).split(" "))[0];
    assert.equal(first?.lesson.id, lesson.id, section.title);
    assert.equal(first.section?.part, id, section.title);
  }
}
assert.equal(find(["karpathy", "micrograd"])[0].lesson.id, "scalar_graph");
assert.equal(find(["faiss"])[0].lesson.id, "faiss_search");
assert.equal(find(["definitelyabsentinput"]).length, 0);
assert.equal(find([]).length, lessons.length);
console.log(
  "Search finds every section in all lessons by its title or filename.",
);
