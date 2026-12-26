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
// Figures use the same shapes as the corresponding experiments.
function studioPlate(i) {
  const pigment = "currentColor";
  const poly = (p, more = "") => `<polyline points="${p}" ${more}/>`;
  const curve = (f, start = 76, end = 284, more = "") =>
    poly(
      seq(end - start + 1, (n) => `${start + n},${f(n / (end - start))} `),
      more,
    );
  const pen = 'stroke-width="2.3"';
  const paper = 'fill="var(--paper)"';
  const ring = (x, y, r) =>
    `<circle cx="${x}" cy="${y}" r="${r}" ${paper} stroke-width="1.8"/>`;
  const boxes = (x, y, size, n, m) =>
    area(
      `${x},${y} ${x + size * n},${y} ${x + size * n},${y + size * m} ${x},${y + size * m}`,
      "var(--tint)",
    ) +
    seq(n, (j) => line(x + size * j, y, x + size * j, y + size * m)) +
    seq(m, (k) => line(x, y + size * k, x + size * n, y + size * k));
  switch (i) {
    case 12:
      return (
        `<path d="M90 68 Q135 -20 180 68 Q135 148 90 68 M180 68H270 Q183 197 90 68" stroke-width="2"/>` +
        [90, 180, 270]
          .map(
            (x, n) =>
              ring(x, 68, 15) +
              point(x, 68, 4) +
              [1, 0, -1]
                .map((j) => point(x + j * 10, 123 + (n % 2) * 7, 1.5))
                .join(""),
          )
          .join("") +
        poly("226,62 235,68 226,74", pen)
      );
    case 13:
      return grid(7, 7, (r, c) => {
        const v = (3 * r * r + 11 * c + 5 * c * r) % 12;
        return point(
          125 + 18 * c,
          20 + 18 * r,
          v * 0.63 + 0.5,
          v < 5 ? "var(--tint)" : pigment,
        );
      });
    case 14:
      return seq(5, (r) => {
        const spans = [
          [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
          [2, 1, 1, 1, 2, 1, 1, 1],
          [3, 1, 1, 3, 1, 1],
          [4, 1, 4, 1],
          [5, 5],
        ][r];
        let x = 80;
        return spans
          .map((w, n) => {
            const rect = `<rect x="${x + 2}" y="${24 + r * 22}" width="${w * 20 - 4}" height="16" rx="3" fill="${w > 1 ? (r === 4 ? pigment : "var(--tint)") : "var(--paper)"}"/>`;
            x += w * 20;
            return rect;
          })
          .join("");
      });
    case 15:
      return (
        seq(7, (i) =>
          curve(
            (t) =>
              75 -
              (i - 3) *
                3 *
                Math.exp(t * 1.93) *
                (0.88 + 0.1 * Math.cos(13 * t)),
          ),
        ) + seq(9, (i) => line(83 + i * 24, 22, 83 + i * 24, 130, faint))
      );
    case 16:
      return (
        seq(2, (i) =>
          seq(30, (n) =>
            point(
              180 + (i ? 94 : 42) * Math.cos(n * 0.2094),
              100 - 53 * i + (i ? 29 : 14) * Math.sin(n * 0.2094),
              2.6,
            ),
          ),
        ) +
        mesh(175, 42, 100, 32, -90, 35, 6) +
        line(180, 16, 180, 134, faint)
      );
    case 17:
      return (
        seq(3, (k) => {
          const x = [124, 220, 187][k],
            y = [89, 85, 39][k];
          return (
            seq(36, (j) =>
              point(
                x + Math.cos(j * 2.4) * Math.sqrt(j) * 7,
                y + Math.sin(j * 2.4) * Math.sqrt(j) * 4,
                1.6,
              ),
            ) +
            ring(x, y, 6) +
            point(x, y, 2)
          );
        }) +
        poly("151,18 168,83 173,136", faint) +
        line(168, 83, 269, 32, faint)
      );
    case 18:
      return (
        `<path d="M180 24V50H128V73 M180 50H232V73 M128 73V98H99V121 M128 98H157V121 M232 73V98H203V121 M232 98H261V121" stroke-width="2"/>` +
        ring(180, 24, 12) +
        ring(128, 73, 11) +
        ring(232, 73, 11) +
        [99, 157, 203, 261]
          .map((x, n) => point(x, 121, 10, n % 2 ? "var(--tint)" : pigment))
          .join("")
      );
    case 19:
      return (
        line(80, 124, 280, 124) +
        line(80, 124, 80, 20) +
        line(80, 124, 280, 20, faint) +
        seq(9, (j) => {
          const x = 92 + 21 * j,
            y = 116 - 10 * j - 15 * Math.sin(j * 0.59);
          return (
            line(x, 124, x, y, 'stroke-width="12" stroke-opacity=".25"') +
            point(x, y, 3.5)
          );
        }) +
        curve((t) => 116 - 80 * t - 15 * Math.sin(t * 8 * 0.59), 92, 260, pen)
      );
    case 20:
      return (
        boxes(84, 30, 11, 8, 8) +
        area("128,30 172,30 172,74 128,74", pigment) +
        line(172, 30, 220, 33, faint) +
        line(172, 74, 220, 50, faint) +
        seq(
          4,
          (n) =>
            `<rect x="220" y="${33 + n * 23}" width="54" height="17" fill="${n === 0 ? pigment : "var(--tint)"}"/>`,
        )
      );
    case 21:
      return (
        line(78, 125, 280, 125) +
        curve((t) => 126 - 104 * Math.exp(-2 * t), 80, 280, pen) +
        curve((t) => 126 - 82 * Math.exp(-4 * t), 80, 280, faint) +
        seq(9, (n) => point(80 + 25 * n, 126 - 104 * Math.exp(-n / 4), 3.5))
      );
    case 22:
      return (
        ring(178, 75, 56) +
        seq(6, (j) => {
          const x = 178 + 53 * Math.cos(j * 1.13 - 0.25),
            y = 75 + 53 * Math.sin(j * 1.13 - 0.25);
          return line(178, 75, x, y, j === 0 ? pen : faint) + point(x, y, 4);
        }) +
        line(82, 75, 275, 75) +
        point(178, 75, 5)
      );
    case 23: {
      const p = [
        [100, 86],
        [129, 38],
        [169, 72],
        [139, 115],
        [213, 43],
        [236, 99],
        [270, 53],
        [202, 120],
      ];
      return (
        p
          .map(([x, y], j) =>
            p
              .map(([u, v], k) =>
                k > j && Math.hypot(x - u, y - v) < 79 ? line(x, y, u, v) : "",
              )
              .join(""),
          )
          .join("") +
        p
          .map(
            ([x, y], i) => ring(x, y, i % 3 === 0 ? 11 : 7) + point(x, y, 2.4),
          )
          .join("")
      );
    }
    case 24:
      return (
        grid(
          3,
          3,
          (y, x) =>
            `<rect x="${126 + 37 * x}" y="${20 + 37 * y}" width="33" height="33" fill="currentColor" fill-opacity="${x === 1 && y === 1 ? 0.8 : 0.09 * (x + y + 1)}"/>`,
        ) +
        poly("142,37 216,37 216,112", pen) +
        poly("209,101 216,112 223,101", pen) +
        point(142, 37, 4)
      );
    case 25:
      return (
        seq(8, (i) =>
          curve(
            (t) =>
              120 -
              93 *
                Math.exp(
                  -(((t - 0.34 - 0.046 * i) / (0.115 + 0.008 * i)) ** 2),
                ),
          ),
        ) + line(70, 122, 290, 122)
      );
    case 26:
      return seq(260, (j) => {
        const x = (j * 73) % 212,
          t = x / 212;
        return point(
          74 + x,
          77 +
            (1 - t) * (Math.cos(j * 8.15) * 48 + Math.sin(j * 2.8) * 16) +
            t * (j % 2 ? 1 : -1) * 35,
          1.3 + t * 0.8,
        );
      });
    case 27:
      return (
        boxes(82, 33, 7, 3, 12) +
        boxes(135, 65, 7, 9, 3) +
        boxes(219, 33, 7, 9, 12) +
        line(114, 70, 124, 80) +
        line(114, 80, 124, 70) +
        line(204, 71, 213, 71) +
        line(204, 78, 213, 78)
      );
  }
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
    "#c0411e",
    "#2558ad",
    "#147262",
    "#75569d",
    "#2558ad",
    "#147262",
    "#c0411e",
    "#75569d",
    "#c0411e",
    "#147262",
    "#2558ad",
    "#75569d",
    "#147262",
    "#c0411e",
    "#2558ad",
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
  return `<div class="plate" style="--ink:${colors[i]}"><svg aria-hidden="true" viewBox="0 0 360 150" stroke="currentColor" stroke-width="1.15" fill="none" stroke-linejoin="round">${i >= 12 ? studioPlate(i) : art ? art() : plot(i)}</svg></div>`;
}
