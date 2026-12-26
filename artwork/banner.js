// Compose a repository cover from the same artwork, typography and lesson counts.
import { chromium } from "playwright";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { demos } from "../docs/playground.js";
const course = JSON.parse(await readFile("docs/course.json", "utf8"));
const lessons = course.flatMap((m) => m.lessons);
const browser = await chromium.launch({ timeout: 120000 });
try {
  const page = await browser.newPage({
    viewport: { width: 1400, height: 475 },
  });
  page.setDefaultTimeout(120000);
  await mkdir(".work", { recursive: true });
  await writeFile(
    ".work/banner.html",
    `<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="../docs/style.css">
<style>
body{display:grid;align-items:center;grid-template-columns:49% 51%;padding:28px 55px 28px 60px;height:475px}
h1{margin:23px 0 18px;font-size:99px;letter-spacing:-.07em;font-weight:690}
p{font-size:27px;letter-spacing:-.03em;max-width:540px;line-height:1.38}
small{font-size:15px;letter-spacing:.04em;color:#40403c}
.stats{margin-top:38px;gap:16px}
.kicker{font-size:16px}
.heroart{height:408px}
.heroart img{height:100%;width:100%;filter:brightness(1.055) contrast(1.04);mask-image:none}
</style>
<div><div class="kicker">Interactive deep learning course</div>
<h1>PyTorch <em>Atlas</em></h1>
<p>Build neural networks in Python, from your first tensor to a working language model.</p>
<div class="stats"><small>${course.length} modules</small><span></span><small>${lessons.length} labs</small><span></span><small>${Object.keys(demos).length} experiments</small></div></div>
<div class="heroart"><img src="../docs/assets/editions/machine.webp"></div>`,
  );
  await page.goto(pathToFileURL(resolve(".work/banner.html")).href);
  await page.evaluate(async () => {
    await document.fonts.ready;
    await document.querySelector("img").decode();
  });
  await page.screenshot({ path: "artwork/banner.png" });
} finally {
  await browser.close();
}
