// Sample the classifier on a grid. The map and the height field are two
// views of exactly the same probability, not separate fitted models.
import { sigmoid } from "./training.js";
const blue = "#164594",
  red = "#bf3712",
  ink = "#20221f";
const palette = Array.from({ length: 257 }, (_, i) => {
  const t = i / 128 - 1,
    base = t < 0 ? [92, 150, 223] : [248, 129, 75];
  return (
    "rgb(" +
    [254, 251, 241]
      .map((c, j) => Math.round(c + (base[j] - c) * Math.abs(t)))
      .join(",") +
    ")"
  );
});
const color = (p) => palette[Math.round(p * 256)];
const coordinate = (i, n) => (4 * i) / n - 2;
const sample = (net, n) =>
  Array.from({ length: n + 1 }, (_, r) =>
    Float64Array.from({ length: n + 1 }, (_, c) =>
      sigmoid(net.logit(coordinate(c, n), coordinate(r, n))),
    ),
  );
function path(g, vertices, stroke, width, fill) {
  g.beginPath();
  for (const [x, y] of vertices) g.lineTo(x, y);
  if (fill) {
    g.closePath();
    g.fillStyle = fill;
    g.fill();
  }
  if (stroke) {
    g.strokeStyle = stroke;
    g.lineWidth = width;
    g.stroke();
  }
}
function dot(g, x, y, c, rad = 6) {
  g.beginPath();
  g.arc(x, y, rad, 0, 2 * Math.PI);
  g.fillStyle = c;
  g.fill();
  g.lineWidth = 2;
  g.strokeStyle = "#fffdf6";
  g.stroke();
}
function probe(g, x, y) {
  dot(g, x, y, ink, 10);
  path(
    g,
    [
      [x - 19, y],
      [x + 19, y],
    ],
    ink,
    2,
  );
  path(
    g,
    [
      [x, y - 19],
      [x, y + 19],
    ],
    ink,
    2,
  );
  dot(g, x, y, "#ffffff", 2);
}
function text(g, label, x, y, align = "center") {
  g.font = "500 21px ui-monospace,monospace";
  g.fillStyle = "#494d52";
  g.textAlign = align;
  g.fillText(label, x, y);
}

// Interpolate crossings on cell edges. In saddle cells the center value
// determines which two crossings should be connected.
function contour(g, grid, project, dashed = false) {
  g.beginPath();
  const n = grid.length - 1;
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const v = [
        grid[i][j],
        grid[i][j + 1],
        grid[i + 1][j + 1],
        grid[i + 1][j],
      ];
      const xy = [
        [j, i],
        [j + 1, i],
        [j + 1, i + 1],
        [j, i + 1],
      ];
      const crossings = [];
      for (let k = 0; k < 4; k++) {
        const next = (k + 1) % 4;
        if (v[k] >= 0.5 === v[next] >= 0.5) continue;
        const t = (0.5 - v[k]) / (v[next] - v[k]);
        const interpolate = (d) =>
          coordinate(xy[k][d] * (1 - t) + xy[next][d] * t, n);
        crossings.push(project(interpolate(0), interpolate(1), 0.5));
      }
      if (
        crossings.length === 4 &&
        v[0] >= 0.5 !== v.reduce((a, b) => a + b, 0) >= 2
      )
        crossings.unshift(crossings.pop());
      for (let k = 0; k < crossings.length; k += 2) {
        g.moveTo(...crossings[k]);
        g.lineTo(...crossings[k + 1]);
      }
    }
  g.setLineDash(dashed ? [12, 7] : []);
  g.strokeStyle = dashed ? "#514888" : ink;
  g.lineWidth = dashed ? 2.6 : 3;
  g.stroke();
  g.setLineDash([]);
}

export function mapPosition(u, v) {
  // The inverse of the padded map viewport. Clamp in the axis margins.
  const clip = (t) => Math.min(2, Math.max(-2, Math.round(t * 20) / 20));
  return [clip((u * 880 - 466) / 190), clip((313 - v * 680) / 144)];
}
function map(g, net, baseline, points, xy) {
  const project = (x, y) => [466 + x * 190, 313 - y * 144];
  const n = 86,
    grid = sample(net, n);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const p =
        (grid[i][j] + grid[i][j + 1] + grid[i + 1][j] + grid[i + 1][j + 1]) / 4;
      g.fillStyle = color(p);
      g.fillRect(
        86 + (j * 760) / n,
        25 + ((n - i - 1) * 576) / n,
        760 / n + 1,
        576 / n + 1,
      );
    }
  for (let i = -2; i <= 2; i++) {
    const tint = i ? "#44483e30" : "#31352c68";
    path(g, [project(i, -2), project(i, 2)], tint, 1.5);
    path(g, [project(-2, i), project(2, i)], tint, 1.5);
    text(g, i, project(i, 0)[0], 632);
    text(g, i, 66, project(0, i)[1] + 7, "right");
  }
  text(g, "x₁", 466, 662);
  text(g, "x₂", 22, 319);
  contour(g, grid, project);
  if (baseline) contour(g, sample(baseline, 25), project, true);
  for (const [x, y, label] of points)
    dot(g, ...project(x, y), label ? red : blue, 7);
  if (xy) probe(g, ...project(...xy));
}

function surface(g, net, points, xy, degrees) {
  const angle = (degrees * Math.PI) / 180,
    cos = Math.cos(angle),
    sin = Math.sin(angle);
  const depth = (x, y) => x * sin + y * cos;
  // A tilted orthographic camera looks toward the center of the x-y plane.
  const point = (x, y, p = 0) => [
    440 + 132 * (x * cos - y * sin),
    437 - 76 * depth(x, y) - 215 * p,
  ];
  for (let i = -2; i <= 2; i++) {
    path(g, [point(-2, i), point(2, i)], "#57574f5c", 1.7);
    path(g, [point(i, -2), point(i, 2)], "#57574f5c", 1.7);
  }
  const n = 34,
    grid = sample(net, n);
  const patches = [];
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const corners = [
        [j, i],
        [j + 1, i],
        [j + 1, i + 1],
        [j, i + 1],
      ];
      let sum = 0;
      const poly = corners.map(([col, row]) => {
        const p = grid[row][col];
        sum += p;
        return point(coordinate(col, n), coordinate(row, n), p);
      });
      patches.push({
        order: depth(coordinate(j + 0.5, n), coordinate(i + 0.5, n)),
        poly,
        p: sum / 4,
      });
    }
  // Back-to-front order keeps steep sides from showing through the mesh.
  for (const [x, y, label] of points) {
    patches.push({
      order: depth(x, y) - 0.12,
      site: point(x, y, sigmoid(net.logit(x, y))),
      label,
    });
  }
  patches.sort((a, b) => b.order - a.order);
  for (const item of patches) {
    if (item.site) dot(g, ...item.site, item.label ? red : blue, 5);
    else path(g, item.poly, "#42474656", 1.2, color(item.p));
  }
  const corner = [
    [-2, -2],
    [-2, 2],
    [2, -2],
    [2, 2],
  ].sort((a, b) => point(...a)[0] - point(...b)[0])[0];
  const [x, y] = corner;
  path(g, [point(x, y, 0), point(x, y, 1)], ink, 1.7);
  for (const p of [0, 0.5, 1]) {
    const [px, py] = point(x, y, p);
    path(
      g,
      [
        [px - 6, py],
        [px + 6, py],
      ],
      ink,
      2,
    );
    text(g, p, px - 12, py + 6, "right");
  }
  if (xy) probe(g, ...point(...xy, sigmoid(net.logit(...xy))));
}

export function drawBoundary(canvas, net, baseline, points, xy, angle) {
  const g = canvas.getContext("2d");
  g.clearRect(0, 0, canvas.width, canvas.height);
  g.lineJoin = "round";
  if (angle === null) map(g, net, baseline, points, xy);
  else surface(g, net, points, xy, angle);
}
