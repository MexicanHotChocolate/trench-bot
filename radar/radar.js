// The crash radar in the browser: the same transformer as radar/model.py and the same tokens as radar/events.py, without any library.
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

  // [buy, sol, gap, who, part, progress, age, wallets, sellers, app] -> ten small whole numbers
  const token = ([buy, sol, gap, who, part, progress, age, wallets, sellers, app]) => [who + (buy ? 0 : 3), bin(sol, SOL), bin(gap, GAP), buy ? 0 : bin(part, PART),
    bin(progress, PROGRESS), bin(age, AGE), Math.abs(sol * 10 - even(sol * 10)) < .01 ? 1 : 0, bin(wallets, WALLETS), bin(sellers / Math.max(1, wallets), SELLERS), app];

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

  // One net reads one more trade. It never looks ahead, so what it thought about the earlier trades (``past``) still holds and only the new one costs time.
  const read = (p, shape, row, past) => {
    const { width: d, heads, layers, inputs, questions } = shape, size = d / heads, t = past.length, look = new Float32Array(t + 1), mine = [];
    let x = Float32Array.from(p.place.subarray(t * d, t * d + d));
    for (let i = 0; i < inputs.length; i++) for (let j = 0, o = row[i] * d; j < d; j++) x[j] += p['in' + i][o + j];
    past.push(mine);
    for (let n = 0; n < layers; n++) {
      const y = norm(x, p[n + 'n1']), q = times(y, p[n + 'q'], d, d), seen = new Float32Array(d);
      mine.push([times(y, p[n + 'k'], d, d), times(y, p[n + 'v'], d, d)]);
      for (let h = 0; h < heads; h++) {
        const a = new Float32Array(t + 1), from = h * size, to = from + size; let top = -Infinity, sum = 0;
        for (let s = 0; s <= t; s++) { const k = past[s][n][0]; let z = 0; for (let j = from; j < to; j++) z += q[j] * k[j]; a[s] = z / Math.sqrt(size); if (a[s] > top) top = a[s]; }
        for (let s = 0; s <= t; s++) sum += a[s] = Math.exp(a[s] - top);
        for (let s = 0; s <= t; s++) { const w = a[s] / sum, v = past[s][n][1]; look[s] += w / heads / layers; for (let j = from; j < to; j++) seen[j] += w * v[j]; }
      }
      const out = times(seen, p[n + 'o'], d, d); for (let j = 0; j < d; j++) x[j] += out[j];
      const wide = times(norm(x, p[n + 'n2']), p[n + 'a'], d, 2 * d, p[n + 'ab']); for (let j = 0; j < 2 * d; j++) if (wide[j] < 0) wide[j] = 0;
      const more = times(wide, p[n + 'b'], 2 * d, d); for (let j = 0; j < d; j++) x[j] += more[j];
    }
    return { answers: times(norm(x, p.norm), p.ask, d, questions, p.askb), look };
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

  // Follows one coin. add(trade) after every trade, think() for the chance of a crash, what the radar looked at, and a score for every trade's wallet.
  const follow = model => {
    const raw = [], suspect = [], fresh = () => model.nets.map(() => []); let past = fresh(), last = null;
    const together = (ids, at) => { // one more trade for every net; at = which trade of the coin each place in view belongs to
      const all = model.nets.map((p, n) => read(p, model, ids, past[n])), here = at[at.length - 1], s = mean(all.map(r => r.answers[1])), old = suspect[here];
      suspect[here] = old ? [old[0] + s, old[1] + 1] : [s, 1];
      last = { deep: mean(all.map(r => r.answers[0])), look: at.map((i, k) => [mean(all.map(r => r.look[k])), i]) };
    };
    const add = trade => { raw.push(trade); if (raw.length <= model.length) together(token(trade), raw.map((_, i) => i)); else last = null; };
    const think = () => {
      if (!last) { // the view has moved on: the launch and the newest trades are read again
        const n = raw.length, seen = raw.map((_, i) => i).filter(i => i < model.head || i >= n - model.length + model.head); past = fresh();
        seen.forEach((i, k) => together(token(raw[i]), seen.slice(0, k + 1)));
      }
      return { chance: 1 / (1 + Math.exp(-(model.deep * last.deep + model.wide * totals(model, raw) + model.shift))), look: last.look, suspect: suspect.map(s => s ? s[0] / s[1] : 0) };
    };
    return { add, think, raw };
  };
  const chance = (model, trades) => { const coin = follow(model); trades.forEach(coin.add); return coin.think(); };
  return { token, load, follow, chance };
})();
if (typeof module !== 'undefined') module.exports = Radar;
