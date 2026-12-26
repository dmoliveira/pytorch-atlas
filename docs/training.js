// Full-batch binary classification, paired with examples/decision_surface.py.
// This small reverse pass is written out to make each gradient inspectable.
export const datasets = {
  moons: "Two moons",
  rings: "Nested rings",
  xor: "Noisy XOR",
  spirals: "Twin spirals",
};
export const sizes = [0, 4, 12, 32];
export const rates = [0.02, 0.1, 0.4];
export const penalties = [0, 0.001, 0.03];
export const sigmoid = (x) => 1 / (1 + Math.exp(-x));

export class Trainer {
  constructor(bundle, name, width, rate = 0.1, decay = 0.001) {
    if (
      !Object.hasOwn(datasets, name) ||
      !sizes.includes(width) ||
      !rates.includes(rate) ||
      !penalties.includes(decay)
    )
      throw Error("Unknown training setup");
    this.points = bundle.data[name];
    this.config = { name, width, rate, decay };
    this.weights = Float64Array.from(bundle.initial[width]);
    this.gradient = new Float64Array(this.weights.length);
    this.velocity = new Float64Array(this.weights.length);
    this.hidden = new Float64Array(width);
    this.step = 0;
  }

  // Flat parameter order matches nn.utils.parameters_to_vector.
  // Logistic regression stores the two slopes and intercept.
  // The MLP stores [input weights, hidden biases, output weights, output bias].
  logit(x, y) {
    const w = this.weights,
      n = this.config.width;
    if (!n) return w[0] * x + w[1] * y + w[2];
    let z = w[4 * n];
    for (let i = 0; i < n; i++) {
      this.hidden[i] = Math.tanh(
        w[2 * i] * x + w[2 * i + 1] * y + w[2 * n + i],
      );
      z += w[3 * n + i] * this.hidden[i];
    }
    return z;
  }

  evaluate(rows) {
    let loss = 0,
      hits = 0;
    for (const [x, y, target] of rows) {
      const z = this.logit(x, y);
      // Softplus without forming exp(z) for large positive logits.
      loss += Math.max(z, 0) - target * z + Math.log1p(Math.exp(-Math.abs(z)));
      if ((z >= 0 ? 1 : 0) === target) hits++;
    }
    return { loss: loss / rows.length, hits };
  }
  metrics() {
    return {
      step: this.step,
      train: this.evaluate(this.points.train),
      validation: this.evaluate(this.points.validation),
    };
  }

  backward() {
    const g = this.gradient,
      n = this.config.width,
      rows = this.points.train;
    g.fill(0);
    for (const [x, y, target] of rows) {
      // d BCE / d logit is p - target. Average across the training split.
      const d = (sigmoid(this.logit(x, y)) - target) / rows.length;
      if (!n) {
        g[0] += d * x;
        g[1] += d * y;
        g[2] += d;
        continue;
      }
      g[4 * n] += d;
      for (let i = 0; i < n; i++) {
        const h = this.hidden[i];
        g[3 * n + i] += d * h;
        const upstream = d * this.weights[3 * n + i] * (1 - h * h);
        g[2 * i] += upstream * x;
        g[2 * i + 1] += upstream * y;
        g[2 * n + i] += upstream;
      }
    }
    return g;
  }
  update() {
    const g = this.backward(),
      w = this.weights,
      v = this.velocity;
    for (let i = 0; i < w.length; i++) {
      v[i] = 0.9 * v[i] + (g[i] + this.config.decay * w[i]);
      w[i] -= this.config.rate * v[i];
    }
    this.step++;
  }
}
