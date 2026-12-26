// Small, self-contained technical illustrations for the module index.
const seq = (n, fn) => Array.from({ length: n }, (_, i) => fn(i)).join("");
const grid = (n, m, fn) => seq(n, (i) => seq(m, (j) => fn(i, j)));
const line = (x, y, a, b, style = "") =>
  `<path d="M${x} ${y}L${a} ${b}" ${style}/>`;
const point = (x, y, r = 3, c = "currentColor") =>
  `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`;
const area = (points, fill = "var(--paper)") =>
  `<polygon points="${points}" fill="${fill}"/>`;
const faint = 'stroke-opacity=".55" stroke-dasharray="3 3"';
const mesh = (x, y, dx, dy, ex, ey, n = 5) =>
  seq(
    n + 1,
    (i) =>
      line(
        x + (dx * i) / n,
        y + (dy * i) / n,
        x + (dx * i) / n + ex,
        y + (dy * i) / n + ey,
      ) +
      line(
        x + (ex * i) / n,
        y + (ey * i) / n,
        x + (ex * i) / n + dx,
        y + (ey * i) / n + dy,
      ),
  );
function cube() {
  return (
    area("180,9 244,40 180,72 116,40", "#ffffff90") +
    area("116,40 180,72 180,140 116,108", "var(--tint)") +
    area("180,72 244,40 244,108 180,140", "currentColor") +
    mesh(180, 9, -64, 31, 64, 31, 5) +
    mesh(116, 40, 64, 32, 0, 68) +
    `<g stroke="var(--paper)">${mesh(180, 72, 64, -32, 0, 68)}</g>` +
    line(100, 100, 265, 18, faint) +
    line(96, 30, 266, 115, faint)
  );
}
function contour() {
  return (
    `<g transform="translate(177 77) rotate(-20) scale(1 .55)">${seq(9, (i) => `<ellipse rx="${115 - i * 12}" ry="${85 - i * 9}" cx="${i * 2}" stroke-width="1.6"/>`)}</g>` +
    `<path d="M73 42 124 112 145 44 169 90 180 64 192 72" stroke-width="2"/>` +
    [
      [73, 42],
      [124, 112],
      [145, 44],
      [169, 90],
      [180, 64],
      [192, 72],
    ]
      .map(([x, y]) => point(x, y, 4.4))
      .join("")
  );
}
function stack() {
  return (
    grid(3, 3, (i, j) =>
      line(
        118 + i * 43 + j * 20,
        50 - 11 * i + 9 * j,
        118 + i * 43 + j * 20,
        109 - 11 * i + 9 * j,
        faint,
      ),
    ) +
    seq(
      4,
      (i) =>
        `<g transform="translate(0 ${(3 - i) * 21})">${area("107,44 194,13 254,42 167,73", i === 3 ? "var(--paper)" : "var(--tint)")}${mesh(107, 44, 87, -31, 60, 29, 6)}${area("107,44 167,73 167,78 107,49", "var(--tint)")}${area("167,73 254,42 254,47 167,78", "currentColor")}</g>`,
    )
  );
}
function nodes(tree = false) {
  const groups = tree ? [1, 2, 4, 8] : [3, 5, 4, 2];
  return (
    groups
      .map((count, k) => {
        let y = (i) => 75 + (i - (count - 1) / 2) * Math.min(28, 112 / count),
          n = groups[k + 1],
          x = 80 + k * 66;
        return n
          ? grid(count, n, (i, j) =>
              tree && Math.floor(j / 2) !== i
                ? ""
                : line(
                    x,
                    y(i),
                    x + 66,
                    75 + (j - (n - 1) / 2) * Math.min(28, 112 / n),
                    'stroke-opacity=".67"',
                  ),
            )
          : "";
      })
      .join("") +
    groups
      .map((n, k) =>
        seq(n, (i) =>
          point(
            80 + k * 66,
            75 + (i - (n - 1) / 2) * Math.min(28, 112 / n),
            6,
            k % 2 ? "currentColor" : "var(--paper)",
          ),
        ),
      )
      .join("")
  );
}
function pixels(n) {
  return grid(
    n,
    n,
    (i, j) =>
      `<rect x="${117 + (i * 126) / n}" y="${12 + (j * 126) / n}" width="${122 / n}" height="${122 / n}" fill="currentColor" fill-opacity="${n === 7 ? (j > i ? 0.09 : j === i ? 1 : 1 / (i - j + 1)) : 0.05 + 0.8 * Math.sin(0.2 * i * j) ** 2}"/>`,
  );
}
function plot(i) {
  if (i === 5 || i === 8) return pixels(i === 5 ? 12 : 7);
  if (i === 6)
    return seq(
      9,
      (j) =>
        `<polyline points="${seq(220, (x) => `${x + 70},${56 + 5 * j + 32 * Math.sin((x + j * 4) / 15) * Math.sin(x / 70)} `)}"/>`,
    );
  if (i === 7)
    return (
      seq(70, (n) =>
        point(
          140 + Math.cos(n * 3) * 45 + (n % 2) * 87,
          63 + Math.sin(n * 8) * 29 + (n % 2) * 31,
          1 + (n % 4),
        ),
      ) + line(60, 133, 286, 20)
    );
  if (i === 9)
    return (
      area("125,20 235,20 235,130 125,130", "var(--tint)") +
      mesh(140, 35, 80, 0, 0, 80, 8) +
      seq(
        15,
        (j) =>
          line(112, 26 + 7 * j, 125, 26 + 7 * j) +
          line(235, 26 + 7 * j, 248, 26 + 7 * j) +
          line(131 + 7 * j, 7, 131 + 7 * j, 20) +
          line(131 + 7 * j, 130, 131 + 7 * j, 143),
      )
    );
  return (
    line(70, 126, 300, 126) +
    line(70, 126, 70, 15) +
    seq(65, (j) =>
      point(82 + 3 * j, 110 - 1.2 * j + Math.sin(17 * j) * 20, 2.1),
    ) +
    line(70, 116, 294, 25, 'stroke-width="2"')
  );
}
export function plate(i) {
  const colors = [
    "#2558ad",
    "#c0411e",
    "#147262",
    "#7d52a0",
    "#22706a",
    "#244b9b",
    "#c0411e",
    "#71539a",
    "#2558ad",
    "#147262",
    "#bd431d",
    "#75569d",
  ];
  const art = [
    cube,
    contour,
    stack,
    () => nodes(),
    () => nodes(true),
    null,
    null,
    null,
    null,
    null,
    () => nodes(true),
  ][i];
  return `<div class="plate" style="--ink:${colors[i]}"><svg aria-hidden="true" viewBox="0 0 360 150" stroke="currentColor" stroke-width="1.15" fill="none" stroke-linejoin="round">${art ? art() : plot(i)}</svg></div>`;
}
