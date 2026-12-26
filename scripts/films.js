// Render the same diagrams used by the course. Requires Node, Chromium and FFmpeg.
import { chromium } from "playwright";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { writeFile } from "node:fs/promises";
import { films } from "../docs/films.js";
import { preview } from "./serve.js";
const { server, url } = await preview();
const requested = process.argv.slice(2);
const map = {
  byte_pairs: "merges",
  kernel_map: "margin",
  gcn: "neighbors",
  posterior: "diffusion",
};
const browser = await chromium.launch({ timeout: 120000 });
try {
  const page = await browser.newPage();
  page.setDefaultTimeout(120000);
  await page.goto(url + "playground.js");
  await page.evaluate(async (url) => {
    document.body.innerHTML = '<canvas width="1280" height="720"></canvas>';
    window.draw = (await import(url + "playground.js")).draw;
  }, url);
  for (const [id, [title, cues]] of Object.entries(films)) {
    if (requested.length && !requested.includes(id)) continue;
    const demo = map[id] || id;
    const base = (process.env.ATLAS_MEDIA || "docs/media/") + id;
    const ff = spawn(
      "ffmpeg",
      [
        "-v",
        "error",
        "-y",
        "-f",
        "image2pipe",
        "-framerate",
        "15",
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "19",
        "-threads",
        "2",
        "-movflags",
        "+faststart",
        base + ".mp4",
      ],
      { stdio: ["pipe", "inherit", "inherit"] },
    );
    const end = once(ff, "close");
    for (let frame = 0; frame < 360; frame++) {
      const png = await page.evaluate(
        ({ id, title, frame, demo }) => {
          const t = frame / 15,
            canvas = document.querySelector("canvas"),
            c = canvas.getContext("2d");
          const args = {
            byte_pairs: [
              t < 6 ? 0 : t < 12 ? 1 : t < 15 ? 2 : t < 18 ? 3 : t < 21 ? 4 : 5,
            ],
            kernel_map: [
              t < 18 ? 0.55 : 0.55 + 0.1 * (t - 18),
              Math.min(1, Math.max(0, (t - 6) / 6)),
              Math.round(25 + t * 6),
            ],
            gcn: [Math.floor(t / 6), 1],
            posterior: [
              t < 18 ? 0.8 : 0.8 - 0.12 * (t - 18),
              t < 6
                ? -0.65 * (1 - t / 6)
                : t < 12
                  ? 0
                  : t < 18
                    ? 0.1 * (t - 12)
                    : 0.6,
            ],
            descent: [
              0.7,
              Math.min(8, Math.max(0, Math.floor((t - 4) / 2))),
              25 + t * 3,
            ],
            kernels: [Math.min(6, Math.floor(t / 3.6)), 2, 1],
            attention: [
              t < 12 ? 1 : t < 18 ? 1 + (t - 12) / 2 : 4 - 0.64 * (t - 18),
              t < 6 ? 0 : 1,
              4,
            ],
          };
          // Isolate the figure from the previous frame's title, readout and timeline.
          c.fillStyle = "#fbfaf6";
          c.fillRect(0, 0, canvas.width, canvas.height);
          let legend;
          if (demo !== id) {
            const plot = document.createElement("canvas");
            plot.width = 1056;
            plot.height = 576;
            legend = draw(plot.getContext("2d"), demo, args[id]);
            c.drawImage(plot, 112, 36);
          } else {
            legend = draw(c, demo, args[id]);
          }
          c.textAlign = "left";
          c.fillStyle = "#21211f";
          c.font = "bold 30px sans-serif";
          c.fillText(title, 26, 43);
          c.fillStyle = "#22221f";
          c.fillRect(0, 650, 1280, 70);
          c.fillStyle = "white";
          c.font = "25px monospace";
          c.fillText(legend, 26, 693, 1228);
          c.fillStyle = "#ed4a1c";
          c.fillRect(0, 713, (1280 * frame) / 359, 7);
          return canvas.toDataURL().split(",")[1];
        },
        { id, title, frame, demo },
      );
      if (!ff.stdin.write(Buffer.from(png, "base64")))
        await once(ff.stdin, "drain");
    }
    ff.stdin.end();
    if ((await end)[0] !== 0) throw Error("Encoding failed");
    const webm = spawn(
      "ffmpeg",
      [
        "-v",
        "error",
        "-y",
        "-i",
        base + ".mp4",
        "-c:v",
        "libvpx-vp9",
        "-deadline",
        "realtime",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "3",
        "-row-mt",
        "1",
        "-speed",
        "6",
        "-b:v",
        "0",
        "-crf",
        "25",
        base + ".webm",
      ],
      { stdio: "inherit" },
    );
    if ((await once(webm, "close"))[0] !== 0)
      throw Error("VP9 encoding failed");
    const time = (i) => "00:00:" + String(i * 6).padStart(2, "0") + ".000";
    await writeFile(
      base + ".vtt",
      "WEBVTT\n\n" +
        cues
          .map(
            (cue, i) =>
              time(i) + " --> " + time(i + 1) + " line:80%\n" + cue + "\n",
          )
          .join("\n"),
    );
    console.log(base);
  }
} finally {
  server.close();
  await browser.close();
}
