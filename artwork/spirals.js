// Capture a real training run using the same preset as the worked exercise.
import { chromium } from "playwright";
import { preview } from "../scripts/serve.js";
const { server, url } = await preview();
const browser = await chromium.launch({ timeout: 120000 });
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1050 },
  });
  await page.goto(url + "#live/train/spirals,12,0.1,0.001,250,3d,-33,train");
  await page.waitForSelector("#quality strong");
  await page.evaluate(() => document.fonts.ready);
  await page
    .locator(".trainingBench")
    .screenshot({ path: "artwork/spirals.png" });
} finally {
  await browser.close();
  server.close();
}
