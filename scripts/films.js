// Render the same diagrams used by the course. Requires Node, Chromium and FFmpeg.
import { chromium } from "playwright";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { writeFile, readFile } from "node:fs/promises";
import { films } from "../docs/films.js";
const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await page.setContent('<canvas width="1280" height="720"></canvas>');
  await page.addScriptTag({
    content: (await readFile("docs/playground.js", "utf8")).replaceAll(
      "export ",
      "",
    ),
  });
  for (const [id, [title, cues]] of Object.entries(films)) {
    const base = "docs/media/" + id;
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
        ({ id, title, frame }) => {
          const t = frame / 15,
            canvas = document.querySelector("canvas"),
            c = canvas.getContext("2d");
          const args = {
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
          const legend = draw(c, id, args[id]);
          c.textAlign = "left";
          c.fillStyle = "#21211f";
          c.font = "bold 30px sans-serif";
          c.fillText(title, 26, 43);
          c.fillStyle = "#22221f";
          c.fillRect(0, 650, 1280, 70);
          c.fillStyle = "white";
          c.font = "25px monospace";
          c.fillText(legend, 26, 693);
          c.fillStyle = "#ed4a1c";
          c.fillRect(0, 713, (1280 * frame) / 359, 7);
          return canvas.toDataURL().split(",")[1];
        },
        { id, title, frame },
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
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "3",
        "-row-mt",
        "1",
        "-speed",
        "4",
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
  await browser.close();
}
