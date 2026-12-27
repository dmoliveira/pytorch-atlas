import { checkNarration } from "./narration.js";
import assert from "node:assert/strict";
import { preview } from "../scripts/serve.js";
import { readFile, mkdir } from "node:fs/promises";
import { chromium } from "playwright";
import AxeBuilder from "@axe-core/playwright";
import { demos } from "../docs/playground.js";
import { films } from "../docs/films.js";
import { projects } from "../docs/projects.js";
const { server, url: root } = process.env.ATLAS_URL
  ? { url: process.env.ATLAS_URL }
  : await preview();
const capture = Boolean(process.env.ATLAS_CAPTURE);
const browser = await chromium.launch({ timeout: 120000 });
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
  page.setDefaultTimeout(75000);
  page.on("pageerror", (err) => {
    console.error("Reader error", page.url(), err.message, err.stack);
    errors.push(err.message);
  });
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
    if (page.url().split("#")[0] !== root)
      await page.goto(root + "#" + path, { waitUntil: "domcontentloaded" });
    else
      await page.evaluate((target) => {
        location.hash = target;
      }, path);
    try {
      await page.waitForSelector(selector);
    } catch (error) {
      console.log(
        "Navigation failed",
        path,
        page.url(),
        (await page.locator("main").textContent()).slice(0, 125),
        errors.slice(-3),
      );
      throw error;
    }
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
  const catalog = JSON.parse(await readFile("docs/course.json", "utf8"));
  const recordings = JSON.parse(
    await readFile("docs/experiment-results.json", "utf8"),
  );
  const lessons = catalog.flatMap((m) => m.lessons);
  await go("home", ".grid .card");
  await page.evaluate(() => document.fonts.ready);
  await snaps("desktop");
  await audit();
  assert.equal(await page.locator(".card").count(), catalog.length);
  assert.equal(
    await page.innerText('.intro a[href="#library/workshop"]'),
    `${lessons.length} workshops`,
  );
  await page.click(".catTitle .libraryLink");
  await page.waitForSelector(".shelfModule");
  assert.equal(await page.locator(".shelfModule").count(), catalog.length);
  assert.equal(await page.locator(".shelfModule li").count(), lessons.length);
  await page.selectOption("#shelfActivity", "debug");
  await page.selectOption("#shelfTrack", "From scratch");
  assert.equal(await page.locator(".shelfModule li").count(), 16);
  await page.fill(".shelfControls input", "Karpathy micrograd");
  assert.equal(await page.locator(".shelfModule li").count(), 1);
  assert.equal(
    await page.getAttribute(".shelfModule li a", "href"),
    "#lesson/scalar_graph/debug",
  );
  assert(page.url().endsWith("#library/debug"));
  await page.click(".shelfModule li a");
  await page.waitForSelector("#chapter-debug:focus");
  await page.goBack();
  await page.waitForSelector(".shelfControls");
  assert.equal(
    await page.inputValue(".shelfControls input"),
    "Karpathy micrograd",
  );
  assert.equal(await page.inputValue("#shelfTrack"), "From scratch");
  assert.equal(await page.locator(".shelfModule li").count(), 1);
  await audit();
  await page.click('[data-mark="scalar_graph"]');
  await page.click(".shelfCount button");
  await page.selectOption("#shelfState", "saved");
  assert.equal(await page.locator(".shelfModule li").count(), 1);
  await page.click('[data-mark="scalar_graph"]');
  await page.waitForSelector(".shelfResults p");
  await page.click(".shelfCount button");
  for (const kind of [
    "worked",
    "figure",
    "lab",
    "walkthrough",
    "experiment",
    "debug",
    "workshop",
    "challenge",
    "quiz",
    "lessons",
  ]) {
    await page.selectOption("#shelfActivity", kind);
    const urls = await page
      .locator(".shelfModule li a")
      .evaluateAll((links) => links.map((a) => a.getAttribute("href")));
    assert.deepEqual(
      urls,
      lessons.map(
        (l) => "#lesson/" + l.id + (kind === "lessons" ? "" : "/" + kind),
      ),
    );
  }
  await page.selectOption("#shelfActivity", "apply");
  assert.deepEqual(
    await page
      .locator(".shelfModule li a")
      .evaluateAll((links) => links.map((a) => a.getAttribute("href"))),
    lessons.map((l) => `#lesson/${l.id}/apply`),
  );
  await page.click(".library .back");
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
  const firstWorkshop = lessons[0].workshop;
  await page.click(".workshopLink");
  await page.waitForSelector("#chapter-workshop:focus");
  await page.locator(".comparison select").first().selectOption({ index: 2 });
  await page.click(".workshopPlot summary");
  const bars = page.locator(".plotRows button");
  await bars.nth(3).press("Enter");
  assert.equal(
    await page.locator(".comparison select").last().inputValue(),
    "3",
  );
  assert.equal(await bars.nth(3).getAttribute("aria-pressed"), "true");
  await page.selectOption(".workshopPlot select", "2");
  assert.deepEqual(
    await bars.locator("b").allTextContents(),
    firstWorkshop.rows.map((row) => String(row[2])),
  );
  await page.click(".workshopPlot summary");
  assert.equal(
    await page.locator(".comparison dd").first().innerText(),
    "+3.69",
  );
  const answer = page.locator("#workshopValue");
  await answer.fill("2");
  await answer.press("Enter");
  assert.match(await page.innerText("#workshopFeedback"), /Try again/);
  await answer.fill("234/9");
  await answer.press("Enter");
  assert.match(await page.innerText("#workshopFeedback"), /Correct/);
  await page.click(".workshopProgram summary");
  const downloadedWorkshop = page.waitForEvent("download");
  await page.click(".workshopProgram a[download]");
  const workshopFile = await downloadedWorkshop;
  assert.equal(workshopFile.suggestedFilename(), "shapes_workshop.py");
  assert.equal(
    await readFile(await workshopFile.path(), "utf8"),
    firstWorkshop.code + "\n",
  );
  await page.click("#workshopSolution summary");
  assert.match(await page.innerText("#workshopSolution"), /234/);
  await audit();
  await page.reload();
  await page.waitForSelector("#workshopPassed");
  await page.click('.lessonMap a[data-section="apply"]');
  await page.waitForSelector("#chapter-apply:focus");
  const fields = page.locator("#applyForm input");
  await fields.first().fill("15/3");
  await fields.last().fill("0");
  await fields.last().press("Enter");
  assert.deepEqual(
    await page.locator("#applyForm [role=status]").allTextContents(),
    ["Correct", "Try again"],
  );
  assert.equal(await page.isVisible("#applyPassed"), false);
  await page.click(".applyStep details summary");
  await fields.last().fill("4");
  await page.click("#applyForm button");
  await page.waitForSelector("#applyPassed");
  await page.click(".applicationSolution summary");
  assert.equal(
    await page.textContent(".applicationSolution pre code"),
    lessons[0].application.code,
  );
  await audit();
  const shapeText = lessons.find((l) => l.id === "shapes").chapter;
  for (const [query, part] of [
    ["calibration change", "experiment"],
    ["Move a single reading", "figure"],
    ["A crop changes the stored image", "debug"],
    ["edge_filter.py", "lab"],
  ]) {
    await page.keyboard.press("/");
    await page.fill("dialog input", query);
    const link = await page.getAttribute("#hits a", "href");
    assert.equal(
      link,
      `#lesson/${part === "lab" ? "kernels" : part === "debug" ? "strides" : "shapes"}/${part}`,
    );
    await page.keyboard.press("Enter");
    await page.waitForSelector("#chapter-" + part + ":focus");
  }
  await go("lesson/shapes", '[data-mark="shapes"]');
  await page.click('.lessonMap a[href$="/worked"]');
  await page.waitForSelector("#chapter-worked:focus");
  const numeric = page.locator("#quantityForm input");
  for (const [value, expected] of [
    ["2x", "Enter a number"],
    ["1/0", "Enter a number"],
    ["1/2/3", "Enter a number"],
    ["42/2", "Correct."],
    ["-1", "Try again"],
    [shapeText.worked.answer, "Correct."],
  ]) {
    await numeric.fill(value);
    await numeric.press("Enter");
    assert((await page.innerText(".quantityStatus")).startsWith(expected));
  }
  assert.equal(await page.isVisible("#quantityPassed"), true);
  await page.click(".quickCheck summary");
  assert(
    (await page.innerText(".quickCheck details")).includes(
      "The total increases",
    ),
  );
  await page.click('.workedGraphic [data-step="1"]');
  assert.equal(await page.innerText("#setting"), "23");
  await page.locator("#figureInput").press("End");
  assert.equal(await page.innerText("#setting"), "34");
  assert.deepEqual(await page.locator(".valueRow b").allTextContents(), [
    "-7",
    "-4",
    "11",
  ]);
  await page.click(".workedGraphic [data-reset]");
  assert.equal(await page.innerText("#setting"), "22");
  await page.locator("#figureInput").press("Home");
  assert.equal(await numeric.inputValue(), shapeText.worked.answer);
  await page.click("#chapter-figure a");
  await page.waitForSelector("#chapter-figure:focus");
  await page.reload();
  await page.waitForSelector("#chapter-figure:focus");
  assert.match(page.url(), /#lesson\/shapes\/figure\/0$/);
  assert.equal(await page.innerText("#setting"), "10");
  assert.equal(await page.isVisible("#quantityPassed"), true);
  await numeric.fill(shapeText.worked.answer);
  await page.click('.lessonMap a[href$="/experiment"]');
  await page.waitForSelector("#chapter-experiment:focus");
  assert.equal(await numeric.inputValue(), shapeText.worked.answer);
  const experimentDownload = page.waitForEvent("download");
  await page.click(".secondProgram a[download]");
  const downloadedProgram = await experimentDownload;
  assert.equal(downloadedProgram.suggestedFilename(), "shapes_experiment.py");
  assert.equal(
    await readFile(await downloadedProgram.path(), "utf8"),
    shapeText.experiment.code + "\n",
  );
  await page.click("#experimentOutput summary");
  await page.waitForFunction(() =>
    document
      .querySelector("#experimentOutput pre")
      .textContent.startsWith("[19.0"),
  );
  assert.equal(
    await page.innerText("#experimentOutput pre"),
    recordings.shapes,
  );
  assert.match(await page.innerText(".runExperiment"), /PyTorch/);
  await page.click('.lessonMap a[href$="/debug"]');
  await page.waitForSelector("#chapter-debug:focus");
  await page.click("header .brand");
  await page.waitForSelector('.intro .primary[href="#lesson/shapes/debug"]');
  await page.click(".intro .primary");
  await page.waitForSelector("#chapter-debug:focus");
  await page.click('[data-patch="1"]');
  assert.match(await page.innerText(".repairFeedback"), /Still different/);
  assert(await page.isHidden("#repairPassed"));
  await page.click('[data-patch="0"]');
  assert.match(await page.innerText(".repairFeedback"), /Matches the target/);
  assert(await page.isVisible("#repairPassed"));
  const repairDownload = page.waitForEvent("download");
  await page.click(".debugCase a[download]");
  const repairFile = await repairDownload;
  assert.equal(repairFile.suggestedFilename(), "shapes_debug.py");
  assert.match(
    await readFile(await repairFile.path(), "utf8"),
    /centered = x - x\.mean\(1, keepdim=True\)/,
  );
  await page.click("#restoreBug");
  assert.equal(await page.innerText(".repairFeedback"), "");
  await page.click('[data-patch="0"]');
  await audit();
  await page.click('.lessonMap a[href$="/challenge"]');
  await page.reload();
  await page.waitForSelector("#chapter-challenge:focus");
  const position = await page.locator("#chapter-challenge").boundingBox();
  const outline = await page.locator(".lessonMap").boundingBox();
  assert(position.y >= outline.y + outline.height && position.y < 100);
  await page.waitForSelector(
    '.lessonMap [aria-current][data-section="challenge"]',
  );
  assert.equal(await page.locator(".part-challenge details[open]").count(), 0);
  await page.click(".part-challenge details:last-child summary");
  assert.match(await page.innerText(".part-challenge"), /21\.6/);
  await page.click('.lessonMap a[href$="/lab"]');
  await page.click("#example summary");
  await page.waitForFunction(() =>
    document.querySelector("#example pre").textContent.includes("torch.Size"),
  );
  await page.click("#example summary");
  await page.fill("#prediction", "Three centered values");
  await page.click(".resolve summary");
  assert.match(await page.innerText(".resolve"), /−1, 0 and 1/);
  await page.fill("#prediction", "");
  await page.click(".resolve summary");
  await snaps("reader");
  await audit();
  await page.click('[data-mark="shapes"]');
  await page.click('.lessonMap a[data-section="quiz"]');
  await page.waitForSelector("#chapter-quiz:focus");
  await page.click('[data-answer="1"]');
  assert.match(await page.innerText("#feedback"), /Try again/);
  assert.equal(
    await page.textContent("#feedback"),
    "Try again. " + lessons[0].review.hints[0].replaceAll("`", ""),
  );
  await page.click('[data-answer="2"]');
  assert.equal(
    await page.textContent("#feedback"),
    "Try again. " + lessons[0].review.hints[1].replaceAll("`", ""),
  );
  await page.click('[data-answer="0"]');
  assert.match(await page.innerText("#feedback"), /Correct/);
  await page.click(".quizVariant summary");
  await page.click('[data-variant="2"]');
  assert.equal(
    await page.textContent("#variantFeedback"),
    "Try again. " + lessons[0].review.variant.hints[1].replaceAll("`", ""),
  );
  await page.click('[data-variant="0"]');
  assert.match(await page.innerText("#variantFeedback"), /Correct/);
  await audit();
  await page.fill("textarea", "Run <one> & compare");
  await page.click("#done");
  await page.reload();
  await page.waitForSelector("textarea");
  assert.equal(await page.inputValue("textarea"), "Run <one> & compare");
  assert.match(await page.innerText("#done"), /Completed/);
  assert.equal(await page.isVisible("#quantityPassed"), true);
  await go("project/calibration", ".investigation");
  await page.click("#seeMilestones");
  await page.waitForSelector(".milestones h2:focus");
  const firstMilestone = page.locator(".milestone").first();
  const evidence = "Run <one> & compare\nA second row";
  await firstMilestone.locator("textarea").fill(evidence);
  await firstMilestone.locator("input").check();
  await page.fill("#projectAnswer", "0");
  await page.click("#projectCheck button");
  assert.match(
    await page.innerText("#projectCheck [role=status]"),
    /Try again/,
  );
  assert.equal(await page.isVisible("#projectPassed"), false);
  await page.fill("#projectAnswer", projects[0].check.answer);
  await page.click("#projectCheck button");
  await page.waitForSelector("#projectPassed");
  const reportDownload = page.waitForEvent("download");
  await page.click("#projectReport");
  const report = await readFile(await (await reportDownload).path(), "utf8");
  assert.match(report, /Run <one> & compare\n    A second row/);
  assert.match(report, /Weeks 1–2/);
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
  assert.match(
    await page.innerText(".progressProjects"),
    /1 of 6 milestones · Check passed/,
  );
  await page.click('.progressProjects a[href="#project/calibration"]');
  await page.waitForSelector("#projectPassed");
  assert.equal(await firstMilestone.locator("textarea").inputValue(), evidence);
  assert.equal(await firstMilestone.locator("input").isChecked(), true);
  assert.equal(
    await page.locator(".milestone[open] small").textContent(),
    "Weeks 3–4",
  );
  await page.click(".progress");
  await page.waitForSelector("#export");
  assert.match(await page.innerText(".progressMath"), /1 \/ 112/);
  assert.match(await page.innerText(".progressRepairs"), /1 \/ 112/);
  assert.match(await page.innerText(".progressWorkshops"), /1 \/ 112/);
  assert.match(
    await page.innerText(".progressApplications"),
    new RegExp(`1 / ${lessons.length}`),
  );
  await page.setInputFiles("input[type=file]", {
    name: "bad.json",
    mimeType: "application/json",
    buffer: Buffer.from("{}"),
  });
  await page.waitForFunction(() =>
    document.querySelector("#toast").innerText.includes("valid"),
  );
  assert.equal(await page.innerText(".note"), "Run <one> & compare");
  // Recover a missed answer, keep lesson progress separate and round-trip the review date.
  await page.click('a[href="#practice"]');
  await page.waitForSelector("#deck");
  assert.equal(await page.inputValue("#deck"), "due");
  assert.equal(await page.textContent("#toast"), "");
  await snaps("review");
  await audit();
  await page.click("#startReview");
  await page.click(".reviewContext summary");
  await page.waitForSelector(".reviewContext pre");
  await fits();
  await page.click(".reviewContext summary");
  await page.click('[data-choice="1"]');
  assert.match(await page.innerText("#rationale"), /Review this one/);
  assert(
    (await page.textContent("#rationale")).includes(
      lessons[0].review.hints[0].replaceAll("`", ""),
    ),
  );
  await snaps("review-answer");
  await audit();
  await page.click("#nextReview");
  await page.click("#retryReview");
  assert.equal(await page.textContent("#reviewTitle"), lessons[0].question);
  await page.click('[data-choice="0"]');
  await page.click("#nextReview");
  assert.match(await page.innerText("#reviewTitle"), /1 of 1 correct/);
  await page.click("#chooseAgain");
  assert.match(
    await page.innerText("#dueCount"),
    /0 ready now · 1 scheduled later/,
  );
  await page.selectOption("#deck", "saved");
  assert.match(await page.innerText("#startReview"), /5 questions/);
  await page.click("#startReview");
  await page.click("#stopReview");
  await go("practice/01", '#deck option[value="01"][selected] >> xpath=..');
  assert.equal(await page.inputValue("#deck"), "01");
  await page.click("#startReview");
  const prompt = lessons[0].review.variant.question.replaceAll("`", "");
  const seen = [];
  for (let n = 1; n <= 4; n++) {
    seen.push(await page.textContent("#reviewTitle"));
    assert.match(
      await page.innerText(".reviewStripe"),
      new RegExp("Question " + n + " of 4", "i"),
    );
    await page.click('[data-choice="0"]');
    await page.click("#nextReview");
  }
  assert.match(await page.innerText("#reviewTitle"), /4 of 4 correct/);
  assert(seen.includes(prompt));
  await page.click('nav a[href="#exercises"]');
  await page.waitForSelector(".exerciseRow");
  await page.locator(".coding .guide-art img").evaluate((el) => el.decode());
  assert.equal(await page.locator(".exerciseRow").count(), catalog.length);
  await snaps("exercises");
  await audit();
  await page.selectOption("#codingLevel", { label: "From scratch" });
  assert.equal(await page.locator(".exerciseRow").count(), 4);
  await page.click('.exerciseRow[href="#exercise/13"]');
  await page.waitForSelector("#recordExercise");
  assert.match(await page.innerText("h1"), /Send gradients/);
  const source = await readFile("docs/exercises/13.py", "utf8");
  const fetchFile = page.waitForEvent("download");
  await page.click(".codingActions a[download]");
  const starter = await fetchFile;
  assert.equal(starter.suggestedFilename(), "13.py");
  assert.equal(await readFile(await starter.path(), "utf8"), source);
  await snaps("exercise13");
  await page.click(".inspectChecks summary");
  await page.waitForSelector(".inspectSource code");
  assert.equal(await page.textContent(".inspectSource code"), source);
  await page.click(".inspectChecks summary");
  await page.click(".codingHint summary");
  await page.click(".referenceSolution summary");
  assert.match(
    await page.textContent(".referenceSolution code"),
    /grad\[parent\] \+=/,
  );
  await audit();
  await page.click("#recordExercise");
  assert.equal(
    await page.getAttribute("#recordExercise", "aria-pressed"),
    "true",
  );
  await page.reload();
  await page.waitForSelector('#recordExercise[aria-pressed="true"]');
  await page.selectOption("#jumpProblem", "#exercise/14");
  await page.waitForSelector('.codingActions a[href="exercises/14.py"]');
  await page.click(".codingNav a");
  await page.check("#remaining");
  assert.equal(await page.locator(".exerciseRow").count(), catalog.length - 1);
  await page.click("#search");
  await page.fill("dialog input", "exercise reverse");
  await page.keyboard.press("Enter");
  await page.waitForSelector('.codingActions a[href="exercises/13.py"]');
  await go("progress", "#export");
  const reviewFile = page.waitForEvent("download");
  await page.click("#export");
  const scheduledFile = await (await reviewFile).path();
  const restored = JSON.parse(await readFile(scheduledFile, "utf8"));
  assert.deepEqual(restored.coded, ["module-12"]);
  assert.equal(restored.reviews.shapes.stage, 1);
  assert.equal(Object.keys(restored.reviews).length, 4);
  assert.deepEqual(restored.done, ["shapes"]);
  await page.evaluate(() => localStorage.clear());
  await page.reload();
  await page.waitForSelector("#import");
  page.once("dialog", (dlg) => dlg.accept());
  await page.setInputFiles("input[type=file]", scheduledFile);
  await page.waitForSelector(".note");
  assert.match(await page.innerText(".progressExercises"), /1 \/ 28/);
  await page.click('a[href="#practice"]');
  await page.waitForSelector(".reviewSchedule");
  assert.match(
    await page.innerText("#dueCount"),
    /0 ready now · 4 scheduled later/,
  );
  await page.click(".reviewSchedule summary");
  assert.match(await page.innerText(".reviewSchedule"), /Tomorrow/);
  await go("classics/language", ".guide-head");
  await page.waitForSelector(
    '.studios [aria-current][href="#classics/language"]',
  );
  assert.equal(await page.locator(".paper").count(), 16);
  await page.evaluate(() => document.fonts.ready);
  await snaps("classics");
  await audit();
  for (const art of ["geometry", "vision", "frontier"]) {
    await page.click('.studios a[href="#classics/' + art + '"]');
    await page.waitForSelector('.guide-art img[src$="' + art + '.webp"]');
    await page.evaluate(() =>
      document.querySelector(".guide-art img").decode(),
    );
    assert.equal(await page.locator(".paper").count(), 16);
    await fits();
    await snaps("path-" + art);
  }
  await page.keyboard.press("/");
  await page.fill("dialog input", "Karpathy micrograd");
  await page.keyboard.press("Enter");
  await page.waitForSelector('[data-mark="scalar_graph"]');
  await page.fill("#prediction", "My answer <7> & why");
  await page.reload();
  await page.waitForSelector("#prediction");
  assert.equal(await page.inputValue("#prediction"), "My answer <7> & why");
  await page.click(".resolve summary");
  assert.equal(
    await page.innerText(".your-guess"),
    "You predicted “My answer <7> & why”",
  );
  await page.fill(".inline-demo input[type=range] >> nth=0", "-2");
  await page.click(".inline-demo .controls a");
  await page.waitForSelector(".calc form");
  assert.match(page.url(), /play\/graph\/-2,1$/);
  assert.match(await page.innerText("output"), /dy\/dx = -3/);
  await page.fill(".calc input", "1");
  await page.click(".calc button");
  assert.match(await page.innerText("#feedback"), /Try again/);
  await page.fill(".calc input", "−3");
  await page.click(".calc button");
  assert.match(await page.innerText("#feedback"), /Correct/);
  await page.reload();
  await page.waitForSelector(".calc h2 .icon");
  await audit();
  await ctx.grantPermissions(["clipboard-read", "clipboard-write"], {
    origin: new URL(root).origin,
  });
  await page.click("#copyState");
  await page.waitForFunction(() =>
    document.querySelector("#toast").innerText.includes("copied"),
  );
  assert.equal(
    await page.evaluate(() => navigator.clipboard.readText()),
    root + "#play/graph/-2,1",
  );
  await go("play/graph/99,-3", ".controls");
  await page.waitForFunction(
    () => document.querySelector(".controls input")?.value === "2",
  );
  await go("lesson/tiny_gpt", '[data-mark="tiny_gpt"]');
  await page.click("#example summary");
  await page.waitForFunction(() =>
    document
      .querySelector("#example pre")
      .textContent.includes("copied 16 / 16"),
  );
  await audit();

  // A backup from the original 48-lesson edition has neither predictions nor calculation results.
  const legacy = {
    version: 1,
    saved: ["module-8", "attention"],
    done: lessons.slice(0, 48).map((l) => l.id),
    notes: { shapes: "old note" },
    passed: ["shapes"],
    last: "serving",
  };
  await go("progress", "#import");
  page.once("dialog", (d) => d.accept());
  await page.setInputFiles("input[type=file]", {
    name: "legacy.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(legacy)),
  });
  await page.waitForFunction(
    () => document.querySelector(".note")?.textContent === "old note",
  );
  assert.match(await page.innerText(".progressExercises"), /0 \/ 28/);
  assert.match(await page.innerText(".path-progress"), /48 \/ 48/);
  assert.match(await page.innerText(".progressMath"), /0 \/ 112/);
  assert.match(await page.innerText(".progressRepairs"), /0 \/ 112/);
  assert.match(await page.innerText(".summary"), /2 bookmarks/);
  await page.click(".summary .primary");
  await page.waitForSelector('[data-mark="scalar_graph"]');
  await page.click("#done");
  await go("progress", "#export");
  assert.match(await page.innerText(".path-progress"), /1 \/ 16/);
  await audit();
  await go("home", "#catalog");
  await page.click('[data-level="Classics"]');
  assert.equal(await page.locator(".card").count(), 16);
  await page.click('[data-view="grid"]');
  await page.locator(".studio-section").scrollIntoViewIfNeeded();
  await snaps("newcards");
  await page.click('[data-level="All modules"]');
  await go("play/margin", ".controls");
  await page.waitForFunction(
    () =>
      document.querySelector(".controls h3")?.innerText === "Feature lifting",
  );
  await audit();
  await snaps("projection");
  const mapped = await page
    .locator("#labJump option")
    .evaluateAll((options) => options.map((o) => o.value));
  assert.deepEqual(mapped.sort(), Object.keys(demos).sort());

  for (const [id, [name]] of Object.entries(demos)) {
    console.log("Checking", id);
    await go("play/" + id, ".controls");
    await page.waitForFunction(
      (t) => document.querySelector(".controls h3")?.textContent === t,
      name,
    );
    assert.equal(await page.locator(".calc form").count(), 1);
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
      await page.fill(".calc input", "−0,45");
      await page.click(".calc button");
      assert.match(await page.innerText("#feedback"), /Correct/);
      await audit();
      await page.locator("canvas").scrollIntoViewIfNeeded();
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
    const captions = await page.evaluate(() =>
      Array.from(
        document.querySelector("video").textTracks[0]?.cues || [],
        (c) => [c.startTime, c.endTime, c.text],
      ),
    );
    assert.deepEqual(
      captions,
      films[id][1].map((text, i) => [6 * i, 6 * (i + 1), text]),
      "Speech and WebVTT differ for " + id,
    );
    console.log(id, media);
    if (Math.abs(media[0] - 24) > 0.1 || !(media[1] > 0) || media[2] !== 4)
      errors.push([id, media]);
  }
  await checkNarration(page, go, snaps);
  await go("projects", ".project");
  await audit();
  assert.equal(await page.locator(".studyLinks a").count(), 2);
  await page.click('a[href="#study/language"]');
  await page.waitForSelector("#completion");
  await page.locator("#replay input").press("End");
  assert.equal(await page.innerText("#checkpoint"), "400");
  assert.equal(await page.innerText("#completion"), "hoot hoot.");
  assert.match(await page.innerText("#replay"), /34 \/ 36/);
  await page.selectOption("#prompt", "35");
  assert.match(await page.innerText("#generated"), /duck/);
  await snaps("gpt");
  await audit();
  await go("study/digits", "#preds");
  await page.selectOption("#sample", "8");
  await page.selectOption("#seed", "53");
  await page.locator("#replay input").press("Home");
  assert.equal(await page.innerText("#direction"), "One left");
  assert.equal(await page.locator("#pixelgrid rect").count(), 64);
  await snaps("study");
  await audit();
  await page.click('a[href="#live/digits"]');
  await page.waitForSelector(".predictions b");
  const digits = () => page.locator(".predictions b").allTextContents();
  assert.deepEqual(await digits(), ["7", "7"]);
  await page.locator("#moveX").press("ArrowRight");
  assert.deepEqual(await digits(), ["1", "7"]);
  await page.click(".classification .scoreTable summary");
  await page.waitForSelector("#digitScores td");
  assert.match(await page.innerText("#digitScores"), /42.798/);
  await page.click(".classification .scoreTable summary");
  assert.equal(await page.locator("#featureMap i").count(), 64);
  await page.selectOption("#whichLayer", "2");
  await page.selectOption("#whichNet", "1");
  assert.equal(await page.locator("#featureMap i").count(), 16);
  await page.locator("#channel").press("End");
  assert.match(await page.innerText("#channelValue"), /16 of 16/);
  await page.locator("#angle").press("End");
  assert.equal(await page.innerText("#angleValue"), "52°");
  await page.click("#centerInk");
  await page.click("#clearDrawing");
  await page.focus("[data-pixel='0']");
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Space");
  const ink = (i) => page.getAttribute(`[data-pixel="${i}"]`, "aria-label");
  assert.match(await ink(1), /ink 100%/);
  await page.click("#undoDrawing");
  assert.match(await ink(1), /ink 0%/);
  const cell = await page.locator('[data-pixel="0"]').boundingBox();
  const lastCell = await page.locator('[data-pixel="63"]').boundingBox();
  await page.mouse.move(cell.x + 8, cell.y + 8);
  await page.mouse.down();
  await page.mouse.move(lastCell.x + 8, lastCell.y + 8);
  await page.mouse.up();
  assert.match(await ink(27), /ink 100%/);
  await page.click("#erase");
  assert.equal(
    await page
      .locator("#erase")
      .evaluate((el) =>
        el
          .getAnimations()
          .some((a) =>
            ["background-color", "color"].includes(a.transitionProperty),
          ),
      ),
    false,
    "Pressed labels should never fade through the color of the fill.",
  );
  await page.click('[data-pixel="27"]');
  assert.match(await ink(27), /ink 0%/);
  await page.selectOption("#sourceDigit", "1");
  await page.selectOption("#modelSeed", "17");
  await audit();
  await snaps("live-digits");
  await page.click('a[href="#live/language"]');
  await page.waitForSelector("#scores button");
  await audit();
  await snaps("live-gpt");
  await page.click("#tokenTable summary");
  assert.equal(await page.locator("#tokenScores tr").count(), 28);
  assert.match(await page.innerText("#tokenScores"), /99.8198/);
  await page.click("#tokenTable summary");
  const matrix = await page.locator("#matrix").boundingBox();
  assert.equal(matrix.width, matrix.height);
  await page.selectOption("#blockId", { label: "2" });
  await page.selectOption("#headId", { label: "2" });
  assert.match(await page.innerText("#strongest"), /82\.[78]%/);
  assert.equal(await page.locator("#keys span").nth(23).textContent(), "w");
  await page.locator(".attBench").scrollIntoViewIfNeeded();
  await snaps("gpt-attention");
  await page.click("#nextToken");
  assert.equal(await page.textContent("#continuation"), "h");
  await page.click("#finishLine");
  assert.equal(await page.textContent("#continuation"), "hoot hoot.↵");
  await page.click("#undoToken");
  assert.equal(await page.textContent("#continuation"), "hoot hoot.");
  await page.selectOption("#examplePrefix", "1");
  await page.click("#finishLine");
  assert.equal(await page.textContent("#continuation"), "meow meow.↵");
  await page.selectOption("#blockId", { label: "2" });
  await page.selectOption("#headId", { label: "4" });
  await page.locator("#queryPos").press("Home");
  assert.match(await page.innerText("#strongest"), /100.0%/);
  assert((await page.locator("#keys .masked").count()) > 25);
  await page.fill("#prefix", "by the ");
  await page.locator("#temperature").press("End");
  await page.selectOption("#strategy", "sample");
  await page.click("#finishLine");
  const sample = await page.textContent("#continuation");
  await page.click("#restart");
  await page.click("#finishLine");
  assert.equal(await page.textContent("#continuation"), sample);
  await page.fill("#prefix", "<b>invalid</b>");
  assert(await page.isDisabled("#nextToken"));
  assert.equal(await page.textContent("#sourceText"), "");
  await page.fill("#prefix", "");
  assert.equal(await page.locator("#keys span").count(), 1);
  const forced = await page.innerText("#scores button:nth-child(2) b");
  await page.click("#scores button:nth-child(2)");
  assert.equal(
    (await page.textContent("#continuation")).replace(" ", "␣"),
    forced,
  );
  await page.fill("#prefix", "a".repeat(62));
  await page.click("#finishLine");
  assert(await page.isDisabled("#nextToken"));
  await page.press("body", "/");
  await page.fill("dialog input", "live model");
  assert.equal(await page.locator('#hits [href^="#live/"]').count(), 3);
  await page.keyboard.press("Escape");
  assert.equal(await page.locator("dialog").isVisible(), false);
  await go("live/train", "#runFit");
  await page.waitForSelector("#quality strong");
  await audit();
  await page.selectOption("#dataShape", "rings");
  await page.click("#weightsView summary");
  await page.waitForFunction(() =>
    document.querySelector("#derivation").textContent.includes("next w"),
  );
  const firstStep = (await page.innerText("#derivation"))
    .split("\n")
    .at(-1)
    .split("=")
    .at(-1)
    .trim();
  assert(Number.isFinite(parseFloat(firstStep)));
  await page.click("#stepFit");
  assert(
    (await page.innerText("#derivation")).split("\n")[0].endsWith(firstStep),
  );
  await page.click("#weightsView summary");
  await page.click("#finishFit");
  assert.match(await page.innerText("#quality"), /127 \/ 128/);
  assert.match(await page.innerText("#simpleBaseline"), /65 \/ 128/);
  await page.click("#logView summary");
  await page.waitForSelector("#snapshots tbody tr");
  assert.equal(await page.locator("#snapshots tbody tr").count(), 22);
  await page.click("#logView summary");
  await page.selectOption("#neurons", "0");
  assert.match(await page.innerText("#updates"), /0 \/ 500/);
  await page.click("#finishFit");
  assert.match(await page.innerText("#quality"), /65 \/ 128/);
  await page.selectOption("#neurons", "12");
  await page.selectOption("#dataShape", "spirals");
  await page.click("#runFit");
  await page.waitForFunction(
    () => !document.querySelector("#updates").textContent.startsWith("Step 0 "),
  );
  await page.click("#runFit");
  await page.click("#resetFit");
  await page.click("#finishFit");
  await page.click("#map3");
  assert.match(await page.innerText(".surfacePanel h2"), /Class 1 probability/);
  await page.selectOption("#subset", "validation");
  await page.locator("#surfaceAngle").press("Home");
  assert.equal(await page.innerText("#rotationValue"), "-180°");
  await page.click("#copyRun");
  await page.waitForFunction(() =>
    document.querySelector("#copied").textContent.includes("500"),
  );
  const permalink = await page.evaluate(() => navigator.clipboard.readText());
  assert.equal(
    permalink,
    root + "#live/train/spirals,12,0.1,0.001,500,3d,-180,validation",
  );
  const downloaded = page.waitForEvent("download");
  await page.click("#downloadRun");
  const file = await downloaded;
  const run = JSON.parse(await readFile(await file.path(), "utf8"));
  assert.equal(run.history.length, 501);
  assert.equal(run.history.at(-1).validation.hits, 127);
  assert.equal(run.history.at(-1).linear.hits, 97);
  assert.equal(run.weights.length, 49);
  await go("home", "#catalog");
  await go(permalink.split("#")[1], "#quality strong");
  assert.equal(await page.getAttribute("#map3", "aria-pressed"), "true");
  assert.equal(await page.inputValue("#subset"), "validation");
  assert.equal(await page.inputValue("#surfaceAngle"), "-180");
  assert.match(
    await page.innerText("#trainingCommand"),
    /--data spirals --width 12 --steps 500/,
  );
  await snaps("train-3d");
  await page.click("#map2");
  await page.click("#boundary", { position: { x: 160, y: 220 } });
  await page.waitForSelector("#probeValue");
  const point = await page.innerText("#probeValue");
  await page.locator("#axisY").press("End");
  assert.notEqual(await page.innerText("#probeValue"), point);
  await page.selectOption("#rate", "0.02");
  assert.match(await page.innerText("#updates"), /0 \/ 500/);
  await go("lesson/boosting", '[data-mark="boosting"]');
  await page.click("#example summary");
  await page.waitForSelector("#example .curve");
  await go("projects", ".project");
  assert.equal(await page.locator(".project").count(), projects.length);
  await page.keyboard.press("/");
  await page.fill("dialog input", "project vision");
  await page.keyboard.press("Enter");
  await page.waitForSelector(".investigation");
  assert.match(page.url(), /#project\/vision$/);
  for (const p of projects) {
    await go("project/" + p.id, ".investigation");
    assert.equal(await page.innerText("h1"), p.title);
    assert.equal(await page.locator(".milestone").count(), 6);
    assert.equal(
      await page.getAttribute(".projectFiles a[download]", "href"),
      "projects/" + p.id + ".ipynb",
    );
    assert.equal(
      await page.getAttribute(".projectFiles a.outline", "href"),
      "projects/" + p.id + ".py",
    );
    await page.click(".projectSource summary");
    await page.waitForSelector(".projectSource[data-loaded=true]");
    assert.equal(
      await page.textContent(".projectSource pre code"),
      await readFile("docs/projects/" + p.id + ".py", "utf8"),
    );
    await page.click(".projectSource summary");
    await page.click(".projectResults summary");
    const table = await page
      .locator(".projectResults tbody tr")
      .evaluateAll((rows) =>
        rows.map((r) => [
          r.cells[0].textContent,
          ...[...r.cells].slice(1).map((c) => Number(c.textContent)),
        ]),
      );
    assert.deepEqual(table, p.rows);
    await page.selectOption("#projectSetting", { index: p.rows.length - 1 });
    await page.selectOption("#projectReference", "1");
    const row = p.rows.at(-1);
    const values = await page.locator(".method b").allTextContents();
    assert.deepEqual(values.map(Number), row.slice(1));
    const change = await page
      .locator(".method .difference")
      .last()
      .textContent();
    assert.equal(Number(change), Number((row[3] - row[2]).toFixed(4)));
    await page.fill("#projectAnswer", p.check.answer);
    await page.click("#projectCheck button");
    assert.match(
      await page.innerText("#projectCheck [role=status]"),
      /Correct/,
    );
    await fits();
  }
  await audit();
  await go("lesson/forecast", ".projectLink");
  await page.click('.projectLink[href="#project/forecast"]');
  await page.waitForSelector(".investigation");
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
    await go("project/vision", ".investigation");
    await page.selectOption("#projectReference", "2");
    await page.click(".projectResults summary");
    await fits();
    if (width === 390) await audit();
    for (const [id, target] of [
      ["language", "#prompt"],
      ["digits", "#preds"],
    ]) {
      await go("study/" + id, target);
      await fits();
      if (width === 390) {
        await page.locator(".studyFrame").last().scrollIntoViewIfNeeded();
        await snaps("mobile-" + id);
      }
    }
    for (const [id, target] of [
      ["train", "#quality strong"],
      ["language", "#scores button"],
      ["digits", ".predictions b"],
    ]) {
      await go("live/" + id, target);
      if (id === "train" && width === 390) {
        await page.waitForSelector("#compactFit #stepFit");
        await page.click("#compactFit #stepFit");
        assert.match(await page.innerText("#compactFit small"), /1 \/ 500/);
        await snaps("train-phone");
      }
      await fits();
    }
    await go("exercises", "#codingLevel");
    await fits();
    if (width === 390) await snaps("coding-phone");
    await go("exercise/28", 'a[href="exercises/28.py"]');
    await fits();
    if (width === 390) await snaps("task-phone");
    await page.click(".referenceSolution summary");
    await fits();
    await go("practice/13", "#deck");
    assert.equal(await page.inputValue("#deck"), "13");
    await fits();
    if (width === 390) await snaps("review-phone");
    await page.click("#startReview");
    await page.click(".reviewContext summary");
    await page.waitForSelector(".reviewContext pre");
    await fits();
    await page.click(".reviewContext summary");
    await page.click('[data-choice="0"]');
    await fits();
    await go("classics/vision", ".guide-head");
    await fits();
    await go("lesson/scalar_graph", '[data-mark="scalar_graph"]');
    await fits();
    if (width <= 390) {
      await page.click(".magnify");
      await fits();
      assert(
        await page.evaluate(
          () =>
            document.querySelector(".drawing").scrollWidth >
            document.querySelector(".drawing").clientWidth,
        ),
      );
      await page.click(".magnify");
    }
    await go("play/attention", ".controls");
    await fits();
    await go("lesson/parallel", '[data-mark="parallel"]');
    await fits();
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await go("lesson/shapes", "#chapter-idea");
  const sectionPicker = page.getByLabel("Jump to lesson section");
  await sectionPicker.selectOption("figure");
  await page.waitForSelector("#chapter-figure:focus");
  await page.press("#figureInput", "End");
  await sectionPicker.selectOption("challenge");
  await page.waitForSelector("#chapter-challenge:focus");
  await sectionPicker.selectOption("figure");
  await page.waitForSelector("#chapter-figure:focus");
  assert.equal(await page.innerText("#setting"), "34");
  await page.click(".sectionPicker button");
  await page.waitForSelector(".reader h1:focus");
  await page.waitForFunction(() => scrollY === 0);
  assert.equal(await sectionPicker.inputValue(), "");
  await sectionPicker.selectOption("idea");
  await page.waitForSelector("#chapter-idea:focus");
  await audit();
  for (const [i, m] of catalog.entries()) {
    const id = String(i + 1).padStart(2, "0");
    await go(
      "exercise/" + id,
      '.codingActions a[href="exercises/' + id + '.py"]',
    );
    assert.equal(await page.innerText("h1"), m.challenge.title);
    assert.equal(
      await page.getAttribute(".problemRead a[download]", "href"),
      "notebooks/" + id + ".ipynb",
    );
    assert.equal(
      await page.textContent(".referenceSolution code"),
      m.challenge.answer,
    );
    await fits();
  }
  for (const l of lessons) {
    await go("lesson/" + l.id, '[data-mark="' + l.id + '"]');
    assert.equal(await page.innerText("h1"), l.title);
    assert.equal(await page.locator(".lessonMap a").count(), 11);
    const answers = l.application.steps.map((step) => step.answer);
    const checked = await page.evaluate((answers) => {
      const form = document.getElementById("applyForm");
      form.querySelectorAll("input").forEach((field, i) => {
        field.value = answers[i];
      });
      form.requestSubmit();
      return Array.from(
        form.querySelectorAll('[role="status"]'),
        (e) => e.textContent,
      );
    }, answers);
    assert.deepEqual(checked, ["Correct", "Correct"], l.id);
    assert.equal(
      await page.textContent(".applicationSolution pre code"),
      l.application.code,
    );
    const variants = await page.evaluate(() => {
      const root = document.querySelector(".debugCase");
      const inspect = () => {
        if (root.scrollWidth > root.clientWidth + 1)
          throw Error(location.hash + " overflows");
        return {
          output: root.querySelector("#observed").textContent,
          source: decodeURIComponent(
            root.querySelector("a[download]").href.split(",")[1],
          ),
          feedback: root.querySelector(".repairFeedback").textContent,
          marked: root.querySelector("mark").textContent,
        };
      };
      root.querySelector("#restoreBug").click();
      const results = [inspect()];
      for (const index of [1, 0]) {
        root.querySelector(`[data-patch="${index}"]`).click();
        results.push(inspect());
      }
      return results;
    });
    assert.equal(variants[0].output, l.repair.observed);
    assert.equal(variants[0].source, l.repair.code + "\n");
    for (const [i, opt] of l.repair.options.entries()) {
      const visible = variants[2 - i];
      const rendered = l.repair.code.split("\n");
      rendered[l.repair.line] = opt.line + "  # edit";
      assert.equal(visible.source, rendered.join("\n") + "\n");
      assert.equal(visible.output, opt.output);
      assert(visible.feedback.endsWith(opt.reason));
      assert.equal(visible.marked, rendered[l.repair.line]);
    }
    const caseData = l.workshop;
    if (caseData.views) {
      const images = await page
        .locator(".pixelPanels figure")
        .evaluateAll((figures) =>
          figures.map((f) => [
            f.querySelector("figcaption").textContent,
            f.querySelectorAll(".pixelGrid i").length,
          ]),
        );
      assert.deepEqual(
        images,
        Object.entries(caseData.views).map(([name, grid]) => [
          name,
          grid.flat().length,
        ]),
        l.id,
      );
    }
    const outcomes = await page
      .locator(".workshopData tbody tr")
      .evaluateAll((trs) =>
        trs.map((tr) => [...tr.children].map((td) => td.textContent)),
      );
    assert.deepEqual(
      outcomes,
      caseData.rows.map((row) => row.map(String)),
      l.id,
    );
    const plotted = await page.evaluate(() => {
      const plot = document.querySelector(".workshopPlot");
      plot.open = true;
      const select = plot.querySelector("select");
      const columns = Array.from(select.options, (option) => {
        select.value = option.value;
        select.dispatchEvent(new Event("change"));
        return Array.from(
          plot.querySelectorAll(".plotRows button"),
          (button) => {
            const bar = button.querySelector(".barTrack span");
            const track = bar.parentElement.getBoundingClientRect();
            const rect = bar.getBoundingClientRect();
            if (
              rect.left < track.left ||
              rect.right > track.right ||
              !Number.isFinite(rect.width)
            )
              throw Error(
                `Invalid bar geometry for ${location.hash} · ${select.value}`,
              );
            return button.querySelector("b").textContent;
          },
        );
      });
      return columns;
    });
    assert.deepEqual(
      plotted,
      caseData.labels
        .slice(1)
        .map((_, j) => caseData.rows.map((row) => String(row[j + 1]))),
      l.id,
    );
    assert.equal(
      await page.textContent(".workshopProgram pre code"),
      caseData.code,
    );
    const result = await page.evaluate((val) => {
      const input = document.getElementById("workshopValue");
      input.value = val;
      input.form.requestSubmit();
      return document.getElementById("workshopFeedback").textContent;
    }, String(caseData.probe[caseData.target]));
    assert.match(result, /^Correct/, l.id);
    assert.equal(await page.locator(".part-worked table").count(), 1);
    {
      const { frames, start, inputs } = l.figure;
      assert.equal(await page.inputValue("#figureInput"), String(start), l.id);
      const observed = await page.evaluate(() => {
        const slider = document.getElementById("figureInput");
        const root = document.querySelector(".workedGraphic");
        const results = [];
        for (let i = 0; i <= Number(slider.max); i++) {
          slider.value = i;
          slider.dispatchEvent(new Event("input"));
          const text = root.querySelector(".figureData").textContent;
          if (
            root.scrollWidth > root.clientWidth + 1 ||
            /NaN|Infinity|undefined/.test(text)
          )
            throw Error(location.hash + " bad frame " + i);
          results.push([
            slider.getAttribute("aria-valuetext"),
            root.querySelector("figcaption").textContent,
          ]);
        }
        return results;
      });
      assert.deepEqual(
        observed,
        frames.map(([, note], i) => [String(inputs[i]), note]),
        l.id,
      );
    }
    assert.equal(
      await page.innerText("#chapter-walkthrough"),
      l.chapter.walkthrough.title,
    );
    assert.equal(
      await page.textContent(".secondProgram pre code"),
      l.chapter.experiment.code,
    );
    await page.fill("#quantityForm input", l.chapter.worked.answer);
    await page.locator("#quantityForm input").press("Enter");
    assert.match(await page.innerText(".quantityStatus"), /^Correct/);
    assert.equal(
      await page.getAttribute(".code a[download]", "href"),
      "labs/" + l.file,
    );
    await page.evaluate(({ review, why, id }) => {
      const verify = (key, target, hints, reason) => {
        for (const index of [1, 2, 0]) {
          document.querySelector(`[data-${key}="${index}"]`).click();
          const text = document.querySelector(target).textContent;
          const expected = index
            ? "Try again. " + hints[index - 1]
            : "Correct. " + reason;
          if (text !== expected.replaceAll("`", ""))
            throw Error(id + " " + key + " " + index);
        }
      };
      verify("answer", "#feedback", review.hints, why);
      verify(
        "variant",
        "#variantFeedback",
        review.variant.hints,
        review.variant.why,
      );
    }, l);
    await fits();
  }
  await go("library/debug", "#shelfActivity");
  await page.selectOption("#shelfState", "finished");
  assert.equal(await page.locator(".shelfDone").count(), lessons.length);
  await page.selectOption("#shelfTrack", "Foundations");
  assert.equal(await page.locator(".shelfDone").count(), 16);
  await page.selectOption("#shelfState", "open");
  assert(await page.isVisible(".shelfResults p"));
  await page.click(".shelfCount button");
  await fits();
  await audit();
  await go("library/workshop", "#shelfActivity");
  await page.selectOption("#shelfState", "finished");
  assert.equal(await page.locator(".shelfDone").count(), lessons.length);
  await page.selectOption("#shelfState", "open");
  assert(await page.isVisible(".shelfResults p"));
  await go("library/apply", "#shelfActivity");
  await page.selectOption("#shelfState", "finished");
  assert.equal(await page.locator(".shelfDone").count(), lessons.length);
  await page.selectOption("#shelfState", "open");
  assert(await page.isVisible(".shelfResults p"));
  await go("progress", ".progressRepairs");
  assert.match(
    await page.innerText(".progressApplications"),
    new RegExp(`${lessons.length} / ${lessons.length}`),
  );
  assert.match(await page.innerText(".progressRepairs"), /112 \/ 112/);
  assert.match(await page.innerText(".progressWorkshops"), /112 \/ 112/);
  assert.deepEqual(errors, []);
  console.log(
    `${lessons.length} lessons, workshops and debugging exercises, ${Object.keys(demos).length} experiments, ${Object.keys(films).length} videos, live models, study paths, 28 coding exercises, 8 semester projects, both quiz cases, spaced review, backups, 5 widths and axe checks passed`,
  );
} finally {
  await browser.close();
  server?.close();
}
