// The crash radar in the browser: the same tiny transformer as radar/model.py and the same tokens as radar/events.py, without any library.
// tests/offline_checks.py runs it in Node and compares its answers with Python's.
const Radar = (() => {
  const SOL = [.002, .005, .01, .02, .04, .07, .1, .15, .2, .3, .4, .55, .75, 1, 1.35, 1.8, 2.4, 3.2, 4.5, 6.5, 10, 16, 25];
  const GAP = [.5, 1.5, 2.5, 4.5, 8.5, 16.5, 40.5, 120.5, 500.5];
  const PART = [.001, .2, .5, .9, .999];
  const PROGRESS = [1, 2.5, 5, 7.5, 10, 13, 16, 20, 25, 30, 35, 40, 47, 54, 62, 70, 78, 86, 94];
  const AGE = [.5, 5, 15, 40, 90, 180, 350, 700, 1400, 3000, 8000];
  const WALLETS = [8, 15, 25, 40, 60, 85, 120, 170, 240, 340, 500];
  const SELLERS = [.01, .04, .08, .13, .2, .28, .37, .48, .6, .75];
  const bin = (x, edges) => { let i = 0; while (i < edges.length && x >= edges[i]) i++; return i; };
  const even = x => { const f = Math.floor(x), d = x - f; return d > .5 || (d === .5 && f % 2) ? f + 1 : f; };

  // [buy, sol, gap, who, part, progress, age, wallets, sellers] -> nine small whole numbers
  const token = ([buy, sol, gap, who, part, progress, age, wallets, sellers]) => [who + (buy ? 0 : 3), bin(sol, SOL), bin(gap, GAP), buy ? 0 : bin(part, PART),
    bin(progress, PROGRESS), bin(age, AGE), Math.abs(sol * 10 - even(sol * 10)) < .01 ? 1 : 0, bin(wallets, WALLETS), bin(sellers / Math.max(1, wallets), SELLERS)];

  const half = h => { // a 16-bit number from the weights file
    const s = h & 0x8000 ? -1 : 1, e = h >> 10 & 31, f = h & 1023;
    return s * (e === 0 ? f * 2 ** -24 : e === 31 ? (f ? NaN : Infinity) : (1 + f / 1024) * 2 ** (e - 15));
  };
  const load = file => {
    const raw = atob(file.data), nums = new Float32Array(raw.length / 2);
    for (let i = 0; i < nums.length; i++) nums[i] = half(raw.charCodeAt(2 * i) | raw.charCodeAt(2 * i + 1) << 8);
    const nets = []; let at = 0;
    for (let n = 0; n < file.nets; n++) {
      const p = {};
      for (const [name, ...dims] of file.params) { const size = dims.reduce((a, b) => a * b, 1); p[name] = nums.subarray(at, at + size); at += size; }
      nets.push(p);
    }
    return { ...file, nets, data: null };
  };

  const times = (x, m, rows, cols, bias) => { // a row vector times a matrix
    const out = new Float32Array(cols);
    for (let i = 0; i < rows; i++) { const v = x[i]; if (v) for (let j = 0, o = i * cols; j < cols; j++) out[j] += v * m[o + j]; }
    if (bias) for (let j = 0; j < cols; j++) out[j] += bias[j];
    return out;
  };
  const norm = (x, gain) => {
    let s = 0; for (const v of x) s += v * v;
    s = 1 / Math.sqrt(s / x.length + 1e-6);
    return x.map((v, i) => v * s * gain[i]);
  };

  // tokens of the trades so far -> crash score after the last one, and how much the last trade looked at each earlier one
  const run = (p, shape, ids) => {
    const { width: d, heads, layers, inputs } = shape, size = d / heads, look = new Float32Array(ids.length);
    let xs = ids.map((row, t) => {
      const x = Float32Array.from(p.place.subarray(t * d, t * d + d));
      for (let i = 0; i < inputs.length; i++) for (let j = 0, o = row[i] * d; j < d; j++) x[j] += p['in' + i][o + j];
      return x;
    });
    for (let n = 0; n < layers; n++) {
      const ys = xs.map(x => norm(x, p[n + 'n1'])), q = ys.map(y => times(y, p[n + 'q'], d, d)), k = ys.map(y => times(y, p[n + 'k'], d, d)), v = ys.map(y => times(y, p[n + 'v'], d, d));
      xs = xs.map((x, t) => {
        if (n === layers - 1 && t < xs.length - 1) return x; // only the last trade's answer is needed
        const seen = new Float32Array(d);
        for (let h = 0; h < heads; h++) {
          const a = new Float32Array(t + 1); let top = -Infinity, sum = 0;
          for (let s = 0; s <= t; s++) { let z = 0; for (let j = h * size; j < (h + 1) * size; j++) z += q[t][j] * k[s][j]; a[s] = z / Math.sqrt(size); if (a[s] > top) top = a[s]; }
          for (let s = 0; s <= t; s++) sum += a[s] = Math.exp(a[s] - top);
          for (let s = 0; s <= t; s++) { const w = a[s] / sum; if (t === xs.length - 1) look[s] += w / heads / layers; for (let j = h * size; j < (h + 1) * size; j++) seen[j] += w * v[s][j]; }
        }
        const out = times(seen, p[n + 'o'], d, d), y = x.map((e, j) => e + out[j]);
        const wide = times(norm(y, p[n + 'n2']), p[n + 'a'], d, 2 * d, p[n + 'ab']).map(e => Math.max(0, e)), more = times(wide, p[n + 'b'], 2 * d, d);
        return y.map((e, j) => e + more[j]);
      });
    }
    return { score: times(norm(xs[xs.length - 1], p.norm), p.crash, d, 1, p.crashb)[0], look };
  };

  // the linear half: totals over all trades so far, nothing about their order (facts() in radar/train.py)
  const middle = list => { const s = Float64Array.from(list).sort(), n = s.length; return n ? (s[n - 1 >> 1] + s[n >> 1]) / 2 : 0; };
  const mean = list => list.length ? list.reduce((a, b) => a + b, 0) / list.length : 0;
  const totals = (model, raw) => {
    const last = raw[raw.length - 1], n = raw.length, buys = raw.filter(t => t[0]), sales = raw.filter(t => !t[0]), bought = buys.filter(t => t[3] < 2).map(t => t[1]), gaps = raw.slice(1).map(t => t[2]), m = mean(bought);
    const x = [last[5], last[6], last[7], last[8] / last[7], buys.filter(t => t[3] === 2).reduce((a, t) => a + t[1], 0), sales.filter(t => t[3] === 2).length, buys.length / n, middle(bought),
      bought.length ? Math.sqrt(mean(bought.map(v => (v - m) ** 2))) / Math.max(1e-9, m) : 0, mean(gaps.map(v => +(v === 0))), middle(gaps), mean(raw.map(t => +(t[3] === 0))), Math.max(...raw.map(t => t[1])), mean(sales.map(t => t[4])), n / last[7]];
    for (const i of model.logs) x[i] = Math.log(x[i] + .05);
    return x.reduce((a, v, i) => a + model.linear[i] * Math.max(-3, Math.min(3, (v - model.mean[i]) / model.size[i])), model.linear[x.length]);
  };

  // every trade so far -> the chance of a crash, and [how much it looked at a trade, which trade]
  const chance = (model, raw) => {
    const n = raw.length, seen = raw.map((_, i) => i).filter(i => n <= model.length || i < model.head || i >= n - model.length + model.head); // the launch always stays in view
    const ids = seen.map(i => token(raw[i])), all = model.nets.map(p => run(p, model, ids)), deep = mean(all.map(r => r.score));
    const score = model.deep * deep + model.wide * totals(model, raw) + model.shift;
    return { chance: 1 / (1 + Math.exp(-score)), look: seen.map((i, k) => [mean(all.map(r => r.look[k])), i]) };
  };
  return { token, load, chance };
})();
if (typeof module !== 'undefined') module.exports = Radar;
