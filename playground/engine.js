// The same playground as engine.py, for the browser. tests/playground.py checks that both give the same results.
"use strict";

const SLOT_S = 0.216, DELAY = 2, FEE = 0.0125, NETWORK = 0.0005, BET = 0.1, K = 32190, START_SOL = 30, PER_PERCENT = 0.85005, FIRST = 8;
const NEWER = 1798042800, BETS = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5], PROOF = 100;

const buyTokens = (x) => K / x - K / (x + BET / (1 + FEE));
function resultOf(x, tokens) {
  const after = x + BET / (1 + FEE); // our own SOL is still in the curve
  const back = after - K / (K / after + tokens);
  return 100 * ((back * (1 - FEE) - NETWORK) / (BET + NETWORK) - 1);
}

// What a rule gets to see: everything about the coin up to this trade
class Coin {
  constructor() {
    Object.assign(this, { trades: 0, age: 0, progress: 0, price: 1, wallets: 0, sellers: 0, cameBack: 0, creatorSol: 0, creatorSold: false, lastSol: 0, chance: 0, highest: 0, holding: false, held: 0, memory: {} });
    Object.defineProperty(this, "_", { value: { x: START_SOL, tokens: 0, bought: 0, times: [], buys: [0], sells: [0], sol: [0] } }); // not listed, so nobody trips over it
  }
  get profit() { return this.holding ? resultOf(this._.x, this._.tokens) : 0; }
  recent(seconds) {
    const h = this._, from = this.age - seconds, n = h.times.length;
    let a = 0, b = n;
    while (a < b) { const m = (a + b) >> 1; if (h.times[m] < from) a = m + 1; else b = m; }
    return { buys: h.buys[n] - h.buys[a], sells: h.sells[n] - h.sells[a], sol: h.sol[n] - h.sol[a] };
  }
}

function play(rule, d, i) {
  const a = d.stops[i] - d.trades[i], n = d.trades[i], crash = d.crash[i]; // crash: the trade with which it began, or -1
  const coin = new Coin(), h = coin._, bought = new Map(), sold = new Set(), seen = new Set();
  let slot = 0, waiting = "", due = -1, entered = 0, start = 0;
  const slots = new Array(n);
  for (let k = 0; k < n; k++) slots[k] = slot += k ? d.gap[a + k] : 0;
  const done = (k) => ({ coin: d.number[i], bought: entered, sold: slots[k] * SLOT_S, result: resultOf(START_SOL + PER_PERCENT * (d.progress[a + k] / 100), h.tokens), crashed: crash >= 0 && k >= crash, launch: d.start[i] });
  for (let k = 0; k < n; k++) {
    const wallet = d.wallet[a + k], sol = d.sol[a + k], progress = d.progress[a + k] / 100, x = START_SOL + PER_PERCENT * progress;
    start = start || x;
    coin.trades = k + 1; coin.age = slots[k] * SLOT_S; coin.progress = progress; coin.price = (x / start) ** 2; coin.lastSol = sol; h.x = x;
    coin.chance = d.chance[a + k] / 10000; coin.highest = Math.max(coin.highest, coin.chance);
    if (sol > 0) {
      const times = (bought.get(wallet) || 0) + 1;
      bought.set(wallet, times);
      if (times === 2) coin.cameBack++;
    } else if (!sold.has(wallet)) {
      sold.add(wallet);
      coin.sellers = sold.size;
      if (wallet === 0) coin.creatorSold = true;
    }
    seen.add(wallet);
    coin.wallets = seen.size;
    if (k === 0) coin.creatorSol = Math.max(0, sol);
    h.times.push(coin.age);
    h.buys.push(h.buys[k] + (sol > 0 ? 1 : 0)); h.sells.push(h.sells[k] + (sol > 0 ? 0 : 1)); h.sol.push(h.sol[k] + sol);
    const enter = () => { coin.holding = true; h.tokens = buyTokens(x); h.bought = coin.age; entered = coin.age; };
    if (waiting) {
      if (k < due) continue;
      if (waiting === "sell") return done(k);
      enter();
      waiting = "";
    }
    coin.held = coin.holding ? coin.age - h.bought : 0;
    if (k + 1 < FIRST) continue; // coins with fewer trades were not stored, so before that a rule would know that the coin lives on
    const said = rule(coin);
    if (said !== undefined && said !== null && said !== "buy" && said !== "sell") throw new Error(`a rule returns "buy", "sell" or nothing, this one returned ${JSON.stringify(said)}`);
    if (said === (coin.holding ? "sell" : "buy")) {
      due = k;
      while (due + 1 < n && slots[due + 1] <= slots[k] + DELAY) due++; // everybody who trades in these blocks comes before us
      if (due > k) waiting = said;
      else if (said === "sell") return done(k);
      else enter();
    }
  }
  return coin.holding ? done(n - 1) : null;
}

// Gamblers who bet on every trade, with money that isn't in another one (luck/engine.js has the same with more words)
function gamblers(trades) {
  const events = trades.flatMap((t, i) => { const opened = t.launch + t.bought, closed = t.launch + t.sold; return [[closed, closed > opened ? 1 : 3, i], [opened, 2, i]]; }).sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  return BETS.reduce((all, bet) => {
    const stake = [];
    let free = 1;
    for (const [, kind, i] of events) {
      if (kind === 2) free -= stake[i] = bet * free;
      else free = Math.min(1e18, free + stake[i] * (1 + trades[i].result / 100));
    }
    return all + free;
  }, 0) / BETS.length;
}

function score(trades, coins) {
  const r = trades.map((t) => t.result), n = r.length;
  if (!n) return { coins, trades: 0, money: 1 };
  const sorted = [...r].sort((a, b) => a - b), sum = r.reduce((a, b) => a + b, 0), means = [];
  let seed = 7;
  const random = () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  for (let k = 0; k < 1000; k++) { let s = 0; for (let j = 0; j < n; j++) s += r[Math.floor(random() * n)]; means.push(s / n); }
  means.sort((a, b) => a - b);
  return { coins, trades: n, won: r.filter((v) => v > 0).length / n, average: sum / n, typical: n % 2 ? sorted[n >> 1] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2, total: (sum / 100) * (BET + NETWORK),
    low: means[25], high: means[974], withoutBest: n > 1 ? (sum - sorted[n - 1]) / (n - 1) : 0, crashed: trades.filter((t) => t.crashed).length, money: gamblers(trades) };
}

function test(rule, d) {
  const old = [], fresh = [], counts = [0, 0];
  for (let i = 0; i < d.trades.length; i++) {
    const newer = d.start[i] >= NEWER;
    counts[+newer]++;
    const t = play(rule, d, i);
    if (t) (newer ? fresh : old).push(t);
  }
  return { old: score(old, counts[0]), fresh: score(fresh, counts[1]), trades: fresh };
}

function verdict(s, tried) {
  if (s.trades < 20) return ["Too few trades", `Only ${s.trades} trades on the newer coins, that says nothing. Loosen the rule a bit.`];
  if (s.high < 0) return ["It loses money", "And that's not bad luck."];
  if (s.money >= PROOF * tried && s.withoutBest > 0) return ["Proven on these coins", "Now it has to work on coins from another day. Please show me this one."];
  if (s.average <= 0) return ["It loses money", "On average, on the newer coins."];
  return ["Not proven", `It made money, but that can still be luck.${s.withoutBest <= 0 ? " Without its best trade it would have lost." : ""} Gamblers betting on it turned 1 into ${s.money.toFixed(1)}, and proof takes ${PROOF * tried}.`];
}

// The recorded coins as they are packed in the page: one array after the other
function unpack(buffer) {
  const [coins, all] = new Uint32Array(buffer, 0, 2), d = {};
  let at = 8;
  for (const [name, Type, length] of [["number", Int32Array, coins], ["trades", Int32Array, coins], ["crash", Int32Array, coins], ["start", Uint32Array, coins], ["sol", Float32Array, all], ["wallet", Uint16Array, all], ["gap", Uint16Array, all], ["progress", Uint16Array, all], ["chance", Uint16Array, all]]) {
    d[name] = new Type(buffer, at, length);
    at += d[name].byteLength;
  }
  let stop = 0;
  d.stops = d.trades.map((n) => (stop += n));
  return d;
}

if (typeof module !== "undefined") module.exports = { play, test, verdict, unpack, gamblers };
