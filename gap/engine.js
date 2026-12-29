// Why does my live bot make less than its backtest? Reads the two files that Freqtrade writes anyway and pairs the trades. No libraries, nothing gets uploaded.
class CantRead extends Error {}

// ---- the files ----
async function unzip(bytes) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), files = {};
  let end = bytes.length - 22;
  while (end >= 0 && v.getUint32(end, true) !== 0x06054b50) end--;
  if (end < 0) throw new CantRead("This zip file is broken.");
  for (let n = v.getUint16(end + 10, true), at = v.getUint32(end + 16, true); n > 0; n--) {
    const [packed, name, extra, note, start] = [v.getUint32(at + 20, true), v.getUint16(at + 28, true), v.getUint16(at + 30, true), v.getUint16(at + 32, true), v.getUint32(at + 42, true)];
    const from = start + 30 + v.getUint16(start + 26, true) + v.getUint16(start + 28, true), how = v.getUint16(at + 10, true), part = bytes.subarray(from, from + packed);
    files[new TextDecoder().decode(bytes.subarray(at + 46, at + 46 + name))] = async () => new TextDecoder().decode(how ? await new Response(new Blob([part]).stream().pipeThrough(new DecompressionStream("deflate-raw"))).arrayBuffer() : part);
    at += 46 + name + extra + note;
  }
  return files;
}

// Next to the backtest there's also the config and the settings of the strategy, and their names are longer.
async function backtestIn(files) {
  const jsons = Object.keys(files).filter(n => n.endsWith(".json")).sort((a, b) => a.length - b.length);
  if (!jsons.length) throw new CantRead("There's no backtest in this zip file.");
  let fallback = null;
  for (const name of jsons) {
    const text = await files[name]();
    if (fallback === null) fallback = text;
    try { if (JSON.parse(text)?.strategy) return text; } catch {}
  }
  return fallback;
}

// Just enough SQLite to read a table. While Freqtrade runs, the newest trades are only in the file that ends with -wal, so that one can come along.
function sqlite(bytes, wal) {
  const text = new TextDecoder(), v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), size = v.getUint16(16) === 1 ? 65536 : v.getUint16(16), usable = size - bytes[20], newer = new Map();
  if (wal && wal.length > 32) {
    const w = new DataView(wal.buffer, wal.byteOffset, wal.byteLength), open = new Map();
    for (let at = 32; w.getUint32(8) === size && at + 24 + size <= wal.length && w.getUint32(at + 8) === w.getUint32(16) && w.getUint32(at + 12) === w.getUint32(20); at += 24 + size) {
      open.set(w.getUint32(at), wal.subarray(at + 24, at + 24 + size));
      if (w.getUint32(at + 4)) { for (const [n, p] of open) newer.set(n, p); open.clear(); }
    }
  }
  const page = n => { const p = newer.get(n) || bytes.subarray((n - 1) * size, n * size); if (p.length < size) throw new CantRead("This database isn't complete. Copy it again while the bot is stopped."); return p; };
  const view = p => new DataView(p.buffer, p.byteOffset, p.byteLength);
  const varint = (p, at) => { let x = 0; for (let k = 0; k < 9; k++) { const b = p[at++]; if (k === 8) return [x * 256 + b, at]; x = x * 128 + (b & 127); if (b < 128) break; } return [x, at]; };
  function* rows(root) {
    const p = page(root), d = view(p), top = root === 1 ? 100 : 0, kind = p[top], count = d.getUint16(top + 3);
    if (kind === 5) {
      for (let k = 0; k < count; k++) yield* rows(d.getUint32(d.getUint16(top + 12 + 2 * k)));
      yield* rows(d.getUint32(top + 8));
    } else if (kind === 13) for (let k = 0; k < count; k++) {
      let [long, at] = varint(p, d.getUint16(top + 8 + 2 * k)), id;
      [id, at] = varint(p, at);
      let body;
      if (long <= usable - 35) body = p.subarray(at, at + long);
      else {
        const least = Math.floor((usable - 12) * 32 / 255) - 23, some = least + (long - least) % (usable - 4), here = some <= usable - 35 ? some : least;
        body = new Uint8Array(long); body.set(p.subarray(at, at + here));
        for (let next = d.getUint32(at + here), done = here; done < long && next;) { const q = page(next), n = Math.min(usable - 4, long - done); body.set(q.subarray(4, 4 + n), done); done += n; next = view(q).getUint32(0); }
      }
      const b = view(body), out = [];
      let [head, h] = varint(body, 0), data = head;
      while (h < head) {
        let t; [t, h] = varint(body, h);
        if (t === 0) out.push(null);
        else if (t < 7) { const n = [0, 1, 2, 3, 4, 6, 8][t]; let x = b.getInt8(data); for (let k = 1; k < n; k++) x = x * 256 + body[data + k]; out.push(x); data += n; }
        else if (t === 7) { out.push(b.getFloat64(data)); data += 8; }
        else if (t < 10) out.push(t - 8);
        else { const n = (t - 12) >> 1; out.push(t % 2 ? text.decode(body.subarray(data, data + n)) : null); data += n; }
      }
      out.id = id;  // SQLite keeps this number next to the row, not in it
      yield out;
    }
  }
  return name => {
    const found = [...rows(1)].find(r => r[0] === "table" && r[1] === name);
    if (!found) return null;
    const ddl = found[4].replace(/\/\*[\s\S]*?\*\/|--[^\n]*/g, "");
    const parts = [""]; let deep = 0, q = "";
    for (const c of ddl.slice(ddl.indexOf("(") + 1, ddl.lastIndexOf(")"))) {
      if (q) { if (c === q) q = ""; parts[parts.length - 1] += c; continue; }
      if (c === "'" || c === '"') q = c; else deep += (c === "(") - (c === ")");
      if (c === "," && !deep) parts.push(""); else parts[parts.length - 1] += c;
    }
    const names = parts.map(x => x.trim()).filter(x => x && !/^(primary|foreign|unique|check|constraint)\b/i.test(x)).map(x => x.match(/^["`[]?(\w+)/)?.[1]).filter(Boolean);
    return [...rows(found[3])].map(r => Object.fromEntries(names.map((n, k) => [n, r[k] ?? (n === "id" ? r.id : null)])));
  };
}

const moment = x => x == null ? null : typeof x === "number" ? x : Date.parse(String(x).trim().replace(" ", "T").replace(/(\.\d{3})\d+/, "$1").replace(/(T[\d:.]+)$/, "$1Z"));
const minutes = t => { if (typeof t === "number" && t > 0) return t; const m = /^(\d+)([mhdw])$/.exec(String(t || "")); return m ? m[1] * { m: 1, h: 60, d: 1440, w: 10080 }[m[2]] : 5; };
const reason = r => ({ sell_signal: "exit_signal", custom_sell: "custom_exit", stoploss_on_exchange: "stop_loss", force_sell: "force_exit", emergency_sell: "emergency_exit" })[r] || r || "";
const pairCoin = pair => { const p = String(pair || ""); return p.includes(":") ? p.split(":")[1] : (p.split("/")[1] || ""); };

function avgRate(orders, fallback, priceOf, qtyOf) {
  let sumQ = 0, sumV = 0;
  for (const o of orders) {
    const q = qtyOf(o), p = priceOf(o);
    if (q > 0 && p > 0) { sumQ += q; sumV += q * p; }
  }
  return { rate: sumQ > 0 ? sumV / sumQ : fallback, count: orders.length };
}

function fromBacktest(json, wanted) {
  let j; try { j = JSON.parse(json); } catch { throw new CantRead("This backtest file is broken, I can't read the JSON in it."); }
  const names = Object.keys(j.strategy || {});
  if (!names.length) throw new CantRead("There's no backtest in this file. Freqtrade puts them into user_data/backtest_results, and the name starts with backtest-result.");
  const name = names.includes(wanted) ? wanted : names[0], s = j.strategy[name];
  const end = s.backtest_end_ts ?? moment(s.backtest_end), trades = s.trades.map(t => {
    const short = !!t.is_short, entrySide = short ? "sell" : "buy";
    const orders = Array.isArray(t.orders) ? t.orders.filter(o => !o.is_open && o.order_filled_timestamp !== null) : [];
    const ins = orders.filter(o => o.ft_is_entry ?? (o.ft_order_side === entrySide));
    const outs = orders.filter(o => !(o.ft_is_entry ?? (o.ft_order_side === entrySide)));
    const entryAvg = avgRate(ins, t.open_rate, o => o.safe_price ?? o.average ?? o.price, o => (o.filled ?? o.amount ?? 0));
    const exitAvg = avgRate(outs, t.close_rate, o => o.safe_price ?? o.average ?? o.price, o => (o.filled ?? o.amount ?? 0));
    const entries = entryAvg.count || t.nr_of_successful_entries || 1, exits = exitAvg.count || t.nr_of_successful_exits || 1;
    const multiStake = t.max_stake_amount > 0 && t.stake_amount > 0 && t.max_stake_amount > t.stake_amount * 1.001;
    return { pair: t.pair, short, open: t.open_timestamp ?? moment(t.open_date), close: t.close_timestamp ?? moment(t.close_date), in: entryAvg.rate, out: exitAvg.rate,
      feeIn: t.fee_open || 0, feeOut: t.fee_close || 0, leverage: t.leverage || 1, result: t.profit_ratio, why: reason(t.exit_reason ?? t.sell_reason),
      entries, exits, hasOrders: orders.length > 0, multiStake };
  });
  for (const t of trades) t.cut = t.why === "force_exit" && t.close >= end - 60000 * minutes(s.timeframe);  // still open when the backtest ended
  return { name, names, trades, start: s.backtest_start_ts ?? moment(s.backtest_start), end, step: 60000 * minutes(s.timeframe), timeframe: s.timeframe || "5m", detail: s.timeframe_detail || "", slots: s.max_open_trades > 0 ? s.max_open_trades : Infinity, pairs: s.pairlist || [], coin: s.stake_currency || "" };
}

function fromLive(table) {
  const rows = table("trades");
  if (!rows) throw new CantRead("This database isn't from Freqtrade, there are no trades in it. The right one is called tradesv3.sqlite, or tradesv3.dryrun.sqlite if it ran with fake money.");
  if (!rows.length) throw new CantRead("Your bot hasn't made a single trade yet. If it runs right now, drop the file that ends with -wal too, the newest trades are in there.");
  const byTrade = new Map();
  for (const o of table("orders") || []) {
    if (o.ft_is_open) continue;
    const q = o.filled ?? ((o.status == null || o.status === "closed") ? o.amount : 0);
    if (!(q > 0)) continue;
    if (!byTrade.has(o.ft_trade_id)) byTrade.set(o.ft_trade_id, []);
    byTrade.get(o.ft_trade_id).push(o);
  }
  return rows.map(t => {
    const short = !!t.is_short, entrySide = short ? "sell" : "buy", orders = byTrade.get(t.id) || [];
    const ins = orders.filter(o => o.ft_order_side === entrySide), outs = orders.filter(o => o.ft_order_side !== entrySide);
    const qty = o => Math.max(0, (o.filled ?? o.amount ?? o.ft_amount ?? 0) - (o.ft_fee_base ?? 0));
    const price = o => o.average || o.price || o.stop_price || o.ft_price;
    const entryAvg = avgRate(ins, t.open_rate, price, qty), exitAvg = avgRate(outs, t.close_rate, price, qty);
    const multiStake = t.max_stake_amount > 0 && t.stake_amount > 0 && t.max_stake_amount > t.stake_amount * 1.001;
    return { pair: t.pair, short, open: moment(t.open_date), close: t.is_open ? null : moment(t.close_date), in: entryAvg.rate, out: exitAvg.rate,
      feeIn: t.fee_open || 0, feeOut: t.fee_close || 0, leverage: t.leverage || 1, result: t.close_profit, why: reason(t.exit_reason ?? t.sell_reason),
      strategy: t.strategy || null, timeframe: t.timeframe ?? t.ticker_interval ?? null, coin: t.stake_currency || "",
      entries: entryAvg.count || 1, exits: exitAvg.count || 1, hasOrders: orders.length > 0, multiStake };
  });
}

// ---- the command for a backtest of exactly the days that the bot was live ----
const EXTRA = "--config user_data/config.json --config user_data/fixed_coins.json";
const spanRange = list => {
  let first = Infinity, last = -Infinity;
  for (const t of list) { if (t.open != null && t.open < first) first = t.open; const e = t.close ?? t.open; if (e != null && e > last) last = e; }
  return [first, last];
};

function command(live, wanted = null) {
  const day = (t, more) => new Date(t + more * 864e5).toISOString().slice(0, 10).replaceAll("-", "");
  const stats = new Map();
  for (const t of live) if (t.strategy) {
    const s = stats.get(t.strategy) || { last: -Infinity, count: 0 };
    const at = t.close ?? t.open ?? 0;
    if (at > s.last) s.last = at;
    s.count++;
    stats.set(t.strategy, s);
  }
  const strategies = [...stats.keys()];
  const name = (wanted && stats.has(wanted)) ? wanted : (strategies.sort((a, b) => stats.get(b).last - stats.get(a).last || stats.get(b).count - stats.get(a).count)[0] || "YourStrategy");
  const scoped = stats.has(name) ? live.filter(t => t.strategy === name) : live;
  const [first, last] = spanRange(scoped);
  if (!Number.isFinite(first) || !Number.isFinite(last)) throw new CantRead("The trades in this database don't have dates I can read.");
  const range = `${day(first, 0)}-${day(last, 1)}`;
  const rawTf = scoped.find(t => t.timeframe)?.timeframe;
  const candle = rawTf ? minutes(rawTf) : 5, frame = candle % 10080 === 0 ? `${candle / 10080}w` : candle % 1440 === 0 ? `${candle / 1440}d` : candle % 60 === 0 ? `${candle / 60}h` : `${candle}m`;
  const latestCoin = [...scoped].sort((a, b) => (b.close ?? b.open ?? 0) - (a.close ?? a.open ?? 0)).find(t => t.coin)?.coin;
  const coinList = [...new Set(scoped.map(t => t.coin).filter(Boolean))];
  const forPairs = coinList.length > 1 && latestCoin ? scoped.filter(t => t.coin === latestCoin) : scoped;
  const text = `freqtrade backtesting --strategy ${name} --timerange ${range}`, pairs = [...new Set(forPairs.map(t => t.pair))].sort();
  // Freqtrade doesn't allow a VolumePairList in a backtest. This little config on top of the real one puts the coins in that the bot has traded.
  const fixed = JSON.stringify({ exchange: { pair_whitelist: pairs }, pairlists: [{ method: "StaticPairList" }] }, null, 2);
  return { name, strategies, range, text, first, last, pairs, fixed, data: `freqtrade download-data --timeframes ${frame} --timerange ${day(first, -Math.ceil(500 * candle / 1440) - 1)}-${day(last, 1)}`, both: `${text} ${EXTRA}` };
}

// Out of many backtests, the one whose strategy matches the bot and has the most days in common with it. If two have the same, the newer one.
function pick(live, tests) {
  const def = command(live), byStrat = new Map();
  for (const t of live) if (t.strategy) { if (!byStrat.has(t.strategy)) byStrat.set(t.strategy, []); byStrat.get(t.strategy).push(t); }
  const good = tests.map(t => {
    const peek = fromBacktest(t.json, def.name);
    const match = peek.names.includes(def.name) ? def.name : (peek.names.find(n => byStrat.has(n)) || peek.name);
    const b = match === peek.name ? peek : fromBacktest(t.json, match);
    const scoped = byStrat.get(match) || live, [first, last] = spanRange(scoped);
    const weight = b.name === match && (byStrat.size === 0 || byStrat.has(b.name)) ? (b.name === def.name ? 1 : 0.9) : 0.01;
    return { ...t, back: b, days: weight * Math.max(0, Math.min(last, b.end) - Math.max(first, b.start)) };
  });
  return good.sort((a, b) => Math.abs(b.days - a.days) > 6e4 ? b.days - a.days : b.at - a.at)[0];
}

// ---- the answer ----
const made = (t, a, b, fa, fb) => t.leverage * (t.short ? 1 - b * (1 + fb) / (a * (1 - fa)) : b * (1 - fb) / (a * (1 + fa)) - 1);
const isoDay = t => new Date(t).toISOString().slice(0, 10);

function peak(list) {
  const events = [];
  for (const t of list) {
    events.push([t.open, 1]);
    if (t.close != null) events.push([Math.max(t.open, t.close), -1]);
  }
  events.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let cur = 0, best = 0;
  for (const [, d] of events) { cur += d; if (cur > best) best = cur; }
  return best;
}

function busyAt(trades, queries) {
  const sorted = [...trades].sort((a, b) => a.open - b.open), order = queries.map((q, i) => [q.when, q.pair, i]).sort((a, b) => a[0] - b[0]);
  const heap = [], byPair = new Map(), out = new Array(queries.length);
  const push = item => { heap.push(item); for (let i = heap.length - 1; i > 0;) { const p = (i - 1) >> 1; if (heap[p].close <= heap[i].close) break; [heap[p], heap[i]] = [heap[i], heap[p]]; i = p; } };
  const pop = () => { const top = heap[0], last = heap.pop(); if (heap.length) { heap[0] = last; for (let i = 0;;) { let s = i, l = 2 * i + 1, r = l + 1; if (l < heap.length && heap[l].close < heap[s].close) s = l; if (r < heap.length && heap[r].close < heap[s].close) s = r; if (s === i) break; [heap[i], heap[s]] = [heap[s], heap[i]]; i = s; } } return top; };
  let ti = 0, active = 0;
  for (const [when, pair, idx] of order) {
    while (ti < sorted.length && sorted[ti].open <= when) {
      const t = sorted[ti++];
      active++;
      byPair.set(t.pair, (byPair.get(t.pair) || 0) + 1);
      if (t.close != null) push({ close: t.close, pair: t.pair });
    }
    while (heap.length && heap[0].close <= when) {
      const t = pop();
      active--;
      byPair.set(t.pair, byPair.get(t.pair) - 1);
    }
    out[idx] = { count: active, pairBusy: (byPair.get(pair) || 0) > 0 };
  }
  return out;
}

function compare(back, all) {
  const same = all.filter(t => t.strategy === back.name), live = same.length ? same : all, notes = [];
  const otherStrats = [...new Set(all.map(t => t.strategy).filter(s => s && s !== back.name))];
  if (!same.length && live[0].strategy) notes.push(`The backtest is of ${back.name}, but your bot ran ${live[0].strategy}. Compare the same strategy, or this means nothing.`);
  else if (same.length && otherStrats.length) notes.push(`Your database also has ${all.length - same.length} trades of ${otherStrats.join(", ")}; only ${back.name} is compared.`);
  if (back.names.length > 1) notes.push(`This backtest has ${back.names.length} strategies (${back.names.join(", ")}); comparing ${back.name}.`);
  const beforeWin = Math.min(back.step * 0.25, 120_000); // up to 2m (15s on 1m) clock skew before candle open
  const afterWin = Math.max(90_000, Math.min(back.step * 0.9, 3_600_000)); // 90s grace on 1m for fills, max 1h so separate 4h/1d candles never pair
  const [liveFirst, liveLast] = spanRange(live);
  const from = Math.max(back.start, liveFirst - afterWin), to = Math.min(back.end, liveLast);
  const inside = t => t.open >= from && t.open <= to, b = back.trades.filter(inside), l = live.filter(inside);
  if (!l.length || to <= from) throw new CantRead(`Your backtest and your bot don't share a single day. Run the backtest again for the days your bot was live:\n${command(live, same.length ? back.name : null).text}`);
  if (!l.some(t => t.close != null && t.result != null)) throw new CantRead(live.some(t => t.close != null && t.result != null) ? "Your bot hasn't closed a single trade in those days yet." : "Your bot hasn't closed a single trade yet.");

  const tr = n => `${n} trade${n === 1 ? "" : "s"}`;
  const span = isoDay(from) === isoDay(to) ? isoDay(from) : `${isoDay(from)} to ${isoDay(to)}`;
  const skippedLive = live.filter(t => t.close != null && t.result != null && !inside(t)).length;
  const skippedBack = back.trades.filter(t => !t.cut && !inside(t)).length;
  if (skippedLive) notes.push(`Only ${span} is compared; ${tr(skippedLive)} outside those days ${skippedLive === 1 ? "is" : "are"} left out because the backtest doesn't cover them.`);
  else if (skippedBack) notes.push(`Only ${span} is compared; ${tr(skippedBack)} from the backtest outside your live days ${skippedBack === 1 ? "is" : "are"} left out.`);

  const liveCoins = [...new Set(l.map(t => t.coin).filter(Boolean))];
  let coin = back.coin || liveCoins[0] || "";
  if (liveCoins.length > 1) {
    coin = "";
    notes.push(`Your bot changed its stake currency (${liveCoins.join(", ")}), so every trade counts as 100 in its own currency.`);
  } else if (liveCoins.length === 1 && back.coin && liveCoins[0] !== back.coin) {
    coin = "";
    notes.push(`The backtest uses ${back.coin}, while your live bot traded in ${liveCoins[0]}.`);
  }

  const byKey = new Map();
  for (const y of l) {
    const k = `${y.pair}\0${y.short ? 1 : 0}`;
    if (!byKey.has(k)) byKey.set(k, []);
    byKey.get(k).push(y);
  }
  for (const bucket of byKey.values()) bucket.sort((p, q) => p.open - q.open);
  const close = [];
  for (const x of b) {
    const bucket = byKey.get(`${x.pair}\0${x.short ? 1 : 0}`);
    if (!bucket) continue;
    const lo = x.open - beforeWin, hi = x.open + afterWin;
    let lIdx = 0, rIdx = bucket.length;
    while (lIdx < rIdx) { const m = (lIdx + rIdx) >> 1; if (bucket[m].open < lo) lIdx = m + 1; else rIdx = m; }
    for (let i = lIdx; i < bucket.length && bucket[i].open <= hi; i++) close.push([Math.abs(bucket[i].open - x.open), x, bucket[i]]);
  }
  const pairs = new Map(), taken = new Set();
  for (const [, x, y] of close.sort((p, q) => p[0] - q[0])) if (!pairs.has(x) && !taken.has(y)) { pairs.set(x, y); taken.add(y); }

  const parts = Object.fromEntries(["missed", "extra", "entry", "exit", "moment", "fees", "rest"].map(k => [k, { money: 0, count: 0, why: {} }])), list = [], slip = [];
  const add = (part, x, why) => { const p = parts[part]; p.money += 100 * x; p.count++; if (why) { const w = p.why[why] ??= { count: 0, money: 0 }; w.count++; w.money += 100 * x; } };
  const most = peak(live), usual = peak(back.trades), fewer = most <= 0.6 * usual, livePairs = new Set(live.map(t => t.pair)), backPairs = new Set([...back.pairs, ...back.trades.map(t => t.pair)]);
  const probeAt = Math.min(back.step / 2, 60_000);
  const missedB = b.filter(x => !x.cut && !pairs.has(x));
  const extraL = l.filter(y => !taken.has(y) && y.close != null && y.result != null);
  const liveBusy = busyAt(live, missedB.map(x => ({ when: x.open + probeAt, pair: x.pair }))), backBusy = busyAt(back.trades, extraL.map(y => ({ when: y.open, pair: y.pair })));
  let missedIdx = 0, extraIdx = 0, before = 0, after = 0, both = 0, multiNoOrders = 0, multiApprox = 0, multiExact = 0;

  for (const x of b) {
    const y = pairs.get(x);
    if (x.cut || (y && (y.close == null || y.result == null))) continue;
    before += 100 * x.result;
    if (!y) {
      const busy = liveBusy[missedIdx++];
      const why = !livePairs.has(x.pair) ? "pair" : busy.pairBusy ? "busy" : busy.count >= back.slots || (busy.count >= most && fewer) ? "full" : "signal";
      add("missed", -x.result, why); list.push({ pair: x.pair, open: x.open, back: x.result, live: null, gap: -x.result, what: "missed", why });
      continue;
    }
    both++; after += 100 * y.result;
    const s0 = made(x, x.in, x.out, x.feeIn, x.feeOut), s1 = made(x, y.in, x.out, x.feeIn, x.feeOut), s2 = made(x, y.in, y.out, x.feeIn, x.feeOut), s3 = made(x, y.in, y.out, y.feeIn, y.feeOut);
    const there = x.why === y.why && Math.abs(x.close - y.close) <= afterWin, gap = y.result - x.result, bits = { entry: s1 - s0, [there ? "exit" : "moment"]: s2 - s1, fees: s3 - s2, rest: gap - (s3 - s0) };
    if (x.entries > 1 || y.entries > 1 || x.exits > 1 || y.exits > 1 || x.multiStake || y.multiStake) {
      if ((x.exits > 1 && !x.hasOrders) || (y.exits > 1 && !y.hasOrders) || ((x.multiStake || y.multiStake) && (!x.hasOrders || !y.hasOrders))) multiNoOrders++;
      else if ((x.entries > 1 && x.exits > 1) || (y.entries > 1 && y.exits > 1) || x.entries !== y.entries || x.exits !== y.exits || Math.abs(bits.rest) > 1e-4) multiApprox++;
      else multiExact++;
    }
    for (const [k, d] of Object.entries(bits)) if (Math.abs(d) > 1e-9) add(k, d, k === "moment" ? (x.why === y.why ? "later" : `${x.why || "?"} > ${y.why || "?"}`) : "");
    slip.push((x.short ? -1 : 1) * (y.in / x.in - 1)); if (there) slip.push((x.short ? 1 : -1) * (y.out / x.out - 1));
    const top = Object.keys(bits).sort((p, q) => Math.abs(bits[q]) - Math.abs(bits[p]))[0];
    list.push({ pair: x.pair, open: x.open, back: x.result, live: y.result, gap, what: top, why: top === "moment" ? `${x.why} > ${y.why}` : "" });
  }
  for (const y of extraL) {
    const busy = backBusy[extraIdx++], why = !backPairs.has(y.pair) ? "pair" : busy.pairBusy ? "busy" : busy.count >= back.slots ? "full" : "signal";
    after += 100 * y.result; add("extra", y.result, why); list.push({ pair: y.pair, open: y.open, back: null, live: y.result, gap: y.result, what: "extra", why });
  }
  const guessed = b.filter(t => !t.cut && t.result > 0 && !back.detail && (t.close <= t.open || t.why === "trailing_stop_loss")), won = b.filter(t => !t.cut && t.result > 0);
  const share = won.length ? guessed.reduce((s, t) => s + t.result, 0) / won.reduce((s, t) => s + t.result, 0) : 0;
  const mean = a => a.length ? a.reduce((s, x) => s + x, 0) / a.length : 0, fee = mean(l.flatMap(t => [t.feeIn, t.feeOut])) + Math.max(0, mean(slip));
  if (multiNoOrders) notes.push(`${tr(multiNoOrders)} had several entries or partial exits without full order details, so only the last exit price is in the file and the price split can't be exact.`);
  if (multiApprox) notes.push(`${tr(multiApprox)} had several entries or partial exits; average order prices are used, so the price split is approximate and any remainder lands in rest.`);
  if (!multiNoOrders && !multiApprox && multiExact) notes.push(`${tr(multiExact)} had several entries or partial exits (average order prices used).`);
  if (both < 20) notes.push(`Only ${tr(both)} ${both === 1 ? "is" : "are"} in both. That's few, so look at it as a hint and come back with more.`);
  if (fewer) notes.push(`Your live bot never had more than ${most} trades open at once, the backtest had up to ${usual}. Is max_open_trades the same in both?`);
  const groups = { missed: parts.missed.money, extra: parts.extra.money, price: parts.entry.money + parts.exit.money, moment: parts.moment.money, fees: parts.fees.money, rest: parts.rest.money }, biggest = Object.keys(groups).sort((p, q) => groups[p] - groups[q])[0];
  const cmd = command(live, same.length ? back.name : null);
  return { name: back.name, coin, from, to, span, days: (to - from) / 864e5, before, after, gap: after - before, both, parts, biggest: groups[biggest] < 0 ? biggest : null, worst: groups[biggest], guessed: { count: guessed.length, of: won.length, share }, slip: mean(slip), fee, notes, range: cmd.range, dataCmd: cmd.data, timeframe: back.timeframe, detail: back.detail,
    volumePairList: !!(parts.missed.why.pair || parts.extra.why.pair), trades: list.sort((p, q) => p.gap - q.gap) };
}

// ---- in words ----
const NAMES = { missed: "Trades your live bot didn't make", extra: "Trades only your live bot made", entry: "Different price when it opened", exit: "Different price when it closed", moment: "Closed at another moment", fees: "Different fees", rest: "The rest (funding, partial exits, leverage)" };
const WHY = { pair: "the coin wasn't on the other list", busy: "that coin was still in an older trade", full: "all slots were full", signal: "there was no signal, or the order never got filled", later: "same reason, but earlier or later" };
const ALONE = { ...WHY, pair: "the coin wasn't in the backtest", busy: "the backtest was still in an older trade of that coin", full: "the backtest had all slots full", signal: "the backtest saw no signal there" };

function advice(r, volumePairList = false) {
  if (r.gap >= 0) return [];
  const cfg = (volumePairList || r.volumePairList) ? " " + EXTRA : "";
  const out = [], bad = k => r.parts[k].money < -0.05 * Math.max(20, Math.abs(r.gap)), main = k => Object.entries(r.parts[k].why).sort((a, b) => b[1].count - a[1].count)[0]?.[0], strategy = `--strategy ${r.name} --timerange ${r.range}${cfg}`;
  const signals = (r.parts.missed.why.signal?.count || 0) + (r.parts.extra.why.signal?.count || 0);
  const say = { missed: () => tell("missed"), extra: () => tell("extra"),
    entry: () => out.push({ title: "Your orders get a worse price", text: `On average you pay ${(100 * r.slip).toFixed(2)}% more per order than the backtest thinks. It fills every order at the perfect price. Put what you really pay into the backtest and see if it still makes money:`, run: `freqtrade backtesting ${strategy} --fee ${r.fee.toFixed(5)}`, then: "If it does, try limit orders and leave out coins with little volume." }),
    moment: () => out.push({ title: "It closes trades at another moment", text: `A ${r.timeframe} candle only has four prices, so the backtest guesses what happened inside of it, and it likes to guess in your favor. Let it look closer:`, run: `freqtrade download-data --timeframes ${r.timeframe} 1m --timerange ${r.range}${cfg}\nfreqtrade backtesting ${strategy} --timeframe-detail 1m`, then: "Trailing stops and small ROI targets suffer the most from this." }),
    fees: () => out.push({ title: "You pay more fees than the backtest", text: "Run it again with your real fee:", run: `freqtrade backtesting ${strategy} --fee ${(r.fee - Math.max(0, r.slip)).toFixed(5)}`, then: "" }),
    rest: () => out.push({ title: "Something else is in there", text: "Funding on futures, trades that closed in parts, or another leverage. Look at the single trades below.", run: "", then: "" }) };
  say.exit = say.entry;
  function tell(k) {
    const w = main(k);
    if (w === "signal") out.push({ title: "Your strategy sees something else when it's live", text: `${signals} trades exist on one side only, without any other reason. The usual one: an indicator that looks into the future, or that needs more candles to warm up. Freqtrade can check both:`, run: `freqtrade lookahead-analysis ${strategy}\nfreqtrade recursive-analysis ${strategy}`, then: "If both are clean, look for orders that were never filled in the log of your bot." });
    if (w === "pair") out.push({ title: "The two trade different coins", text: "A list like VolumePairList changes every day, but the backtest only knows the one from today. Use user_data/fixed_coins.json in both and compare again:", run: `${r.dataCmd} ${EXTRA}\nfreqtrade backtesting --strategy ${r.name} --timerange ${r.range} ${EXTRA}`, then: "" });
    if (w === "full") out.push({ title: "All slots were full", text: "When many coins give a signal at once, luck decides which ones get a slot. Use the same max_open_trades in both. If your profit depends on which ones you got, it was luck.", run: "", then: "" });
    if (w === "busy") out.push({ title: "It was still busy with an older trade", text: "This follows from trades that closed at another moment. Fix that first and most of these go away.", run: "", then: "" });
  }
  for (const k of Object.keys(r.parts).filter(bad).sort((a, b) => r.parts[a].money - r.parts[b].money)) say[k]();
  return out.filter((a, k) => out.findIndex(o => o.title === a.title) === k).slice(0, 3);
}

function words(r) {
  const c = r.coin ? " " + r.coin : "", m = x => (x < 0 ? "-" : "+") + Math.abs(x).toFixed(0) + c;
  const top = r.gap >= 0 ? "Your live bot does as well as the backtest" : { missed: "It misses trades that the backtest made", extra: "It makes trades that the backtest didn't", price: "Your orders get worse prices", moment: "It closes trades at the wrong moment", fees: "It pays more fees", rest: "It loses on funding, partial exits or leverage" }[r.biggest];
  const text = `With 100${c} in every trade, the backtest makes ${m(r.before)} from ${r.span} (${Math.max(1, Math.round(r.days))} days). Your live bot made ${m(r.after)}.` + (r.gap < 0 && r.biggest ? (r.worst <= r.gap * 0.995 ? " This alone explains all of it." : ` ${Math.round(100 * r.worst / r.gap)}% of the difference comes from this.`) : "");
  const guess = r.gap < 0 && r.biggest === "moment" && r.guessed.share > 0.25 ? `Careful: ${Math.round(100 * r.guessed.share)}% of the backtest's winnings come from ${r.guessed.count} trades where it had to guess the price inside of a candle.` : "";
  return { top, text, guess };
}

// To paste it somewhere
function summary(r) {
  const c = r.coin ? " " + r.coin : "", line = (name, x) => `${name.padEnd(42)}${((x < 0 ? "-" : "+") + Math.abs(x).toFixed(0)).padStart(7)}${c}`;
  const parts = Object.entries(r.parts).filter(([, p]) => p.count && Math.abs(p.money) >= 0.5).map(([k, p]) => line("  " + NAMES[k], p.money));
  return [`Freqtrade, backtest against live: ${words(r).top}`, `(100${c} in every trade, ${r.span}, ${r.both} trades in both)`, "", line("Backtest", r.before), ...parts, line("Live", r.after), "", "https://mexicanhotchocolate.github.io/trench-bot/gap/"].join("\n");
}

// The live trades in the form that the exam reads
const forExam = live => JSON.stringify({ strategy: { live: { trades: live.filter(t => t.close != null && t.result != null).map(t => ({ pair: t.pair, profit_ratio: t.result, stake_amount: 100, profit_abs: 100 * t.result, open_date: new Date(t.open).toISOString(), close_date: new Date(t.close).toISOString() })) } } });

if (typeof module !== "undefined") module.exports = { pick, summary, forExam, CantRead, unzip, backtestIn, sqlite, fromBacktest, fromLive, compare, command, advice, words, NAMES, WHY, made, EXTRA };
