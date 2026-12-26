import assert from "node:assert/strict";
import {
  bookmarked,
  intervals,
  localDay,
  nextReview,
  queue,
  validReviews,
} from "../docs/review.js";

for (const [year, month, date] of [
  [2026, 2, 8],
  [2026, 9, 4],
  [2026, 10, 1],
  [2026, 11, 31],
]) {
  const day = localDay(new Date(year, month, date, 0, 0));
  assert.equal(day, localDay(new Date(year, month, date, 23, 59)));
  assert.equal(day + 1, localDay(new Date(year, month, date + 1, 0, 1)));
}
const ids = ["a", "b", "c", "d"];
const lessons = ids.map((id, i) => ({ id, i: Math.floor(i / 2) }));
const good = { stage: 2, due: 103 };
for (const valid of [undefined, {}, { a: good }, { b: { stage: 0, due: 111 } }])
  assert(validReviews(valid, ids));
for (const faulty of [
  null,
  [],
  2,
  { x: good },
  { a: null },
  { a: {} },
  { a: { ...good, due: -1 } },
  { a: { ...good, due: 3000000 } },
  { a: { ...good, stage: -1 } },
  { a: { ...good, stage: 8 } },
  { a: { ...good, stage: 2.1 } },
  { a: { ...good, due: "123" } },
  { a: { ...good, extra: true } },
])
  assert(!validReviews(faulty, ids), JSON.stringify(faulty));
let record;
let date = 100;
for (const [index, span] of [...intervals, 120, 120].entries()) {
  record = nextReview(record, true, date);
  assert.deepEqual(record, { stage: Math.min(index + 1, 7), due: date + span });
  assert.deepEqual(nextReview(record, true, date + span - 1), record);
  date += span;
}
const miss = nextReview(record, false, date - 14);
assert.deepEqual(miss, { stage: 0, due: date - 14 });
assert.deepEqual(nextReview(miss, true, date - 14), {
  stage: 1,
  due: date - 13,
});
const state = {
  saved: ["module-0", "b", "d"],
  passed: ["a", "b"],
  done: ["a"],
  reviews: { a: good, c: { stage: 0, due: 98 } },
};
const names = (arr) => arr.map((l) => l.id);
assert.deepEqual(names(bookmarked(state, lessons)), ["a", "b", "d"]);
assert.deepEqual(names(queue(state, lessons, 100)), ["c", "b"]);
assert.deepEqual(names(queue(state, lessons, 105)), ["c", "a", "b"]);
assert.deepEqual(names(lessons), ids);
console.log(
  "Review intervals, early practice, retries, dates, queue order, bookmarks and backup compatibility passed",
);
