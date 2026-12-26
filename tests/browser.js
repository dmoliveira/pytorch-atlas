import assert from "node:assert/strict";
import { preview } from "../scripts/serve.js";
import { readFile, mkdir } from "node:fs/promises";
import { chromium } from "playwright";
import AxeBuilder from "@axe-core/playwright";
import { demos } from "../docs/playground.js";
import { films } from "../docs/films.js";
const { server, url: root } = process.env.ATLAS_URL
  ? { url: process.env.ATLAS_URL }
  : await preview();
const capture = Boolean(process.env.ATLAS_CAPTURE);
const browser = await chromium.launch();
try {
  if (server) {
    const sample = await fetch(root + "media/descent.webm", {
      headers: { Range: "bytes=0-1023" },
    });
    assert.equal(sample.status, 206);
    assert.equal((await sample.arrayBuffer()).byteLength, 1024);
  }
  const ctx = await browser.newContext({
    viewport: { width: 1440, height: 960 },
  });
  const page = await ctx.newPage(),
    errors = [];
  page.setDefaultTimeout(15000);
  page.on("pageerror", (err) => errors.push(err.message));
  page.on("response", (r) => {
    if (r.status() >= 400) errors.push([r.url(), r.status()]);
  });
  const snaps = async (name) => {
    if (capture) {
      await mkdir(".work", { recursive: true });
      await page.screenshot({ path: ".work/" + name + ".png" });
    }
  };
  const go = async (path, selector) => {
    await page.goto(root + "#" + path, { waitUntil: "domcontentloaded" });
    await page.waitForSelector(selector);
  };
  const fits = async () =>
    assert(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= window.innerWidth,
      ),
      page.url() + " overflows",
    );
  const audit = async () => {
    const { violations } = await new AxeBuilder({ page })
      .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
      .analyze();
    for (const v of violations)
      errors.push([
        page.url(),
        v.id,
        v.nodes.slice(0, 4).map((n) => [n.target, n.failureSummary]),
      ]);
  };
  const lessons = JSON.parse(
    await readFile("docs/course.json", "utf8"),
  ).flatMap((m) => m.lessons);
  await go("home", ".grid .card");
  await page.evaluate(() => document.fonts.ready);
  await snaps("desktop");
  await audit();
  assert.equal(await page.locator(".card").count(), 12);
  await page.click('[data-level="Advanced"]');
  assert.equal(await page.locator(".card").count(), 4);
  await page.click('[data-view="list"]');
  await page.click('[data-mark="module-8"]');
  await page.click('a[href="#saved"]');
  await page.waitForSelector(".cards.grid .card");
  assert.equal(await page.locator(".card").count(), 1);
  await page.keyboard.press("/");
  await page.fill("dialog input", "FAISS");
  await page.keyboard.press("Enter");
  await page.waitForSelector("#copy");
  assert.match(page.url(), /faiss_search/);
  await go("lesson/shapes", '[data-mark="shapes"]');
  await page.click("#example summary");
  await page.waitForFunction(() =>
    document.querySelector("#example pre").textContent.includes("torch.Size"),
  );
  await page.click("#example summary");
  await snaps("reader");
  await audit();
  await page.click('[data-mark="shapes"]');
  await page.click('[data-answer="1"]');
  assert.match(await page.innerText("#feedback"), /Try again/);
  await page.click('[data-answer="0"]');
  assert.match(await page.innerText("#feedback"), /Correct/);
  await page.fill("textarea", "Run <one> & compare");
  await page.click("#done");
  await page.reload();
  await page.waitForSelector("textarea");
  assert.equal(await page.inputValue("textarea"), "Run <one> & compare");
  assert.match(await page.innerText("#done"), /Completed/);
  await page.click(".progress");
  await page.waitForSelector("#export");
  await audit();
  assert.equal(await page.innerText(".note"), "Run <one> & compare");
  const download = page.waitForEvent("download");
  await page.click("#export");
  const backup = await (await download).path();
  await page.evaluate(() => localStorage.clear());
  await page.reload();
  await page.waitForSelector("#import");
  page.once("dialog", (dlg) => dlg.accept());
  await page.setInputFiles("input[type=file]", backup);
  await page.waitForSelector(".note");
  assert.equal(await page.innerText(".note"), "Run <one> & compare");
  await page.setInputFiles("input[type=file]", {
    name: "bad.json",
    mimeType: "application/json",
    buffer: Buffer.from("{}"),
  });
  await page.waitForFunction(() =>
    document.querySelector("#toast").innerText.includes("valid"),
  );
  assert.equal(await page.innerText(".note"), "Run <one> & compare");
  for (const [id, [name]] of Object.entries(demos)) {
    await go("play/" + id, ".controls");
    await page.waitForFunction(
      (t) => document.querySelector(".controls h3")?.textContent === t,
      name,
    );
    const start = await page.textContent("output");
    assert(!/NaN|undefined/.test(start));
    const range = page.locator('input[type="range"]').first();
    await range.press("End");
    assert.notEqual(await page.textContent("output"), start, id);
    await page.click("#reset");
    assert.equal(await page.textContent("output"), start);
    if (id === "signals") {
      await page.waitForFunction(
        () => document.querySelector("audio")?.duration === 3,
      );
      await page.evaluate(async () => {
        const a = document.querySelector("audio");
        a.muted = true;
        await a.play();
        a.pause();
      });
      await range.fill("11");
      assert.match(await page.innerText(".frequencies"), /880 Hz .*320 Hz/);
      await snaps("audio");
    }
    if (id === "descent") {
      await snaps("play");
      await audit();
      const canvas = await page.locator("canvas").boundingBox();
      await page.mouse.move(canvas.x + 100, canvas.y + 100);
      await page.mouse.down();
      await page.mouse.move(canvas.x + 160, canvas.y + 100);
      await page.mouse.up();
      assert.notEqual(
        await page.locator('input[type="range"]').last().inputValue(),
        "32",
      );
    }
  }
  for (const id of Object.keys(films)) {
    await go("lesson/" + id, '[data-mark="' + id + '"]');
    const media = await page.evaluate(async () => {
      const v = document.querySelector("video");
      try {
        await Promise.race([
          v.play(),
          new Promise((_, reject) =>
            setTimeout(() => reject(Error("Could not play film")), 12000),
          ),
        ]);
        await new Promise((r) => setTimeout(r, 350));
        v.pause();
        return [v.duration, v.currentTime, v.textTracks[0]?.cues?.length];
      } catch (e) {
        return [
          e.message,
          v.error?.message,
          v.currentSrc,
          v.readyState,
          v.networkState,
        ];
      }
    });
    console.log(id, media);
    if (Math.abs(media[0] - 24) > 0.1 || !(media[1] > 0) || media[2] !== 4)
      errors.push([id, media]);
  }
  await go("projects", ".project");
  await audit();
  assert.equal(await page.locator(".project").count(), 8);
  for (const width of [320, 390, 768, 1024, 1280]) {
    await page.setViewportSize({ width, height: 860 });
    await go("home", "#catalog");
    await fits();
    if (width === 390) {
      await snaps("phone");
      await page.click("#menu");
      await page.click('nav a[href="#projects"]');
      await page.waitForSelector(".project");
      await fits();
    }
    await go("play/attention", ".controls");
    await fits();
    await go("lesson/parallel", '[data-mark="parallel"]');
    await fits();
  }
  await page.setViewportSize({ width: 390, height: 844 });
  for (const l of lessons) {
    await go("lesson/" + l.id, '[data-mark="' + l.id + '"]');
    assert.equal(await page.innerText("h1"), l.title);
    await fits();
  }
  assert.deepEqual(errors, []);
  console.log(
    "48 lessons, 10 experiments, 3 videos, course navigation, quizzes, notes, import/export, 5 widths and axe checks passed",
  );
} finally {
  await browser.close();
  server?.close();
}
