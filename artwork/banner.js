// Compose a repository cover from the same artwork, typography and lesson counts.
import { chromium } from "playwright";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";
import { writeFile, mkdir } from "node:fs/promises";
const browser = await chromium.launch();
try {
  const page = await browser.newPage({
    viewport: { width: 1400, height: 475 },
  });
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
.heroart img{height:100%;width:100%}
</style>
<div><div class="kicker">Interactive deep learning course</div>
<h1>PyTorch <em>Atlas</em></h1>
<p>A hands-on guide to neural networks for computer science and engineering students.</p>
<div class="stats"><small>12 modules</small><span></span><small>48 labs</small><span></span><small>8 projects</small></div></div>
<div class="heroart"><img src="../docs/assets/landscape.webp"></div>`,
  );
  await page.goto(pathToFileURL(resolve(".work/banner.html")).href);
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({ path: "artwork/banner.png" });
} finally {
  await browser.close();
}
