import assert from "node:assert/strict";
import { films } from "../docs/films.js";

// Use the actual HTML video decoder. A controlled speech engine lets us finish
// an utterance early, late or with an error without requiring a system voice.
export async function checkNarration(page, go, snaps) {
  await go("lesson/descent", '[data-mark="descent"]');
  await page.waitForFunction(
    () => document.querySelector("video")?.readyState >= 1,
  );
  await page.evaluate(() => {
    Object.defineProperty(window, "speechSynthesis", {
      configurable: true,
      value: {
        queue: [],
        cancel() {},
        speak(u) {
          this.queue.push(u);
          u.onstart();
        },
      },
    });
    Object.defineProperty(window, "SpeechSynthesisUtterance", {
      configurable: true,
      value: class {
        constructor(text) {
          this.text = text;
        }
      },
    });
  });
  const button = page.locator(".film .listen");
  const latest = () =>
    page.evaluate(() => window.speechSynthesis.queue.at(-1).text);
  const end = () =>
    page.evaluate(() => window.speechSynthesis.queue.at(-1).onend());
  await page.click(".film summary");
  await page.click('[data-cue="2"]');
  await page.waitForFunction(
    () => Math.abs(document.querySelector("video").currentTime - 12.1) < 0.2,
  );
  await page.click(".film summary");
  await page.selectOption(".voiceSpeed", "0.8");
  await page.locator(".film").scrollIntoViewIfNeeded();
  const trackMode = () =>
    page.evaluate(() => document.querySelector("video").textTracks[0].mode);
  const originalMode = await trackMode();
  await button.click();
  assert.equal(await trackMode(), "hidden");
  assert.equal(await latest(), films.descent[1][0]);
  assert.equal(await page.evaluate(() => speechSynthesis.queue[0].rate), 0.8);
  await page.waitForFunction(() => {
    const v = document.querySelector("video");
    return !v.paused && v.currentTime > 0.12 && v.currentTime < 6;
  });
  await snaps("narrated");
  // Let the first video scene finish while the voice is still speaking.
  await page.waitForFunction(() => {
    const v = document.querySelector("video");
    return v.paused && v.currentTime > 5.85 && v.currentTime < 6;
  });
  assert.equal(await latest(), films.descent[1][0]);
  await end();
  await page.waitForFunction(
    () => document.querySelector("video").currentTime > 6.05,
  );
  assert.equal(await latest(), films.descent[1][1]);
  // Finish the second sentence first. The remaining animation must still play.
  await end();
  assert.equal(await latest(), films.descent[1][1]);
  await page.waitForFunction(() => speechSynthesis.queue.length === 3);
  assert.equal(await page.textContent(".nowReading"), films.descent[1][2]);
  await button.click();
  assert.equal(await button.getAttribute("aria-pressed"), "false");
  assert(
    await page.evaluate(() => {
      const v = document.querySelector("video");
      return v.paused && v.controls;
    }),
  );
  assert.equal(await trackMode(), originalMode);
  // A stale callback must not start a new scene after the student pressed Stop.
  await end();
  assert.equal(await page.evaluate(() => speechSynthesis.queue.length), 3);
  await page.emulateMedia({ reducedMotion: "reduce" });
  for (const [id, [, lines]] of Object.entries(films)) {
    await go("lesson/" + id, '[data-mark="' + id + '"]');
    await page.waitForFunction(
      () => document.querySelector("video")?.readyState >= 1,
    );
    await button.click();
    for (const [index, line] of lines.entries()) {
      assert.equal(await latest(), line);
      const [paused, position] = await page.evaluate(() => {
        const v = document.querySelector("video");
        return [v.paused, v.currentTime];
      });
      assert(
        paused && Math.abs(position - (index * 6 + 3)) < 0.2,
        id + " still scene " + index,
      );
      await end();
    }
    assert.equal(await button.getAttribute("aria-pressed"), "false");
    assert(await page.isHidden(".nowReading"));
  }
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await button.click();
  await page.evaluate(() => speechSynthesis.queue.at(-1).onerror());
  assert.match(await page.innerText("#toast"), /No voice/);
  assert(await page.isEnabled(".voiceSpeed"));
  await page.locator(".reader > .row .listen").click();
  assert.equal(await latest(), await page.innerText("h1"));
  const section = page.getByLabel("Narration section");
  const speed = page.getByLabel("Lesson voice speed");
  const player = page.locator(".lessonAudio");
  await player.getByText("Pause").click();
  const paused = await page.evaluate(() => speechSynthesis.queue.length);
  await end();
  await section.selectOption("Example");
  await speed.selectOption("1.5");
  assert.equal(await page.evaluate(() => speechSynthesis.queue.length), paused);
  await player.getByText("Resume").click();
  assert.equal(await latest(), await page.innerText("#chapter-worked"));
  assert.equal(
    await page.evaluate(() => speechSynthesis.queue.at(-1).rate),
    1.5,
  );
  await speed.selectOption("1.2");
  await page.evaluate(() => speechSynthesis.queue.at(-2).onerror());
  assert.equal(
    await page.evaluate(() => speechSynthesis.queue.at(-1).rate),
    1.2,
  );
  assert(await player.isVisible());
  await section.selectOption("Debug");
  assert.equal(await latest(), "Debugging exercise.");
  await end();
  assert.equal(await latest(), await page.innerText("#chapter-debug"));
  await player.getByText("Stop", { exact: true }).click();
  assert(await player.isHidden());
  await go("lesson/shapes", '[data-mark="shapes"]');
  const originalSize = page.viewportSize();
  await page.setViewportSize({ width: 320, height: 730 });
  await page.locator(".reader > .row .listen").click();
  await section.selectOption("Example");
  for (let i = 0; i < 10 && (await latest()) !== "Table."; i++) await end();
  assert.equal(await latest(), "Table.");
  await end();
  assert.equal(
    await latest(),
    "Probe A, 0 s 16, 5 s 19, 10 s 22, Row mean 19.",
  );
  await page.getByLabel("Jump to lesson section").selectOption("worked");
  await page.waitForSelector("#chapter-worked:focus");
  assert(
    await page.evaluate(
      () =>
        document.documentElement.scrollWidth <= innerWidth &&
        document.getElementById("chapter-worked").getBoundingClientRect().top >
          document.querySelector(".lessonMap").getBoundingClientRect().bottom,
    ),
  );
  await snaps("audio-lesson");
  await page.setViewportSize(originalSize);
  await go("projects", ".project");
  const count = await page.evaluate(() => speechSynthesis.queue.length);
  await end();
  assert.equal(await page.evaluate(() => speechSynthesis.queue.length), count);
  await page.reload();
  await page.waitForSelector(".project");
  console.log(
    "Speech event simulation passed with 7 real videos, both timing orders, transcripts, motion preferences, failures, spoken tables, section skipping, voice speed, pause, resume and navigation.",
  );
}
