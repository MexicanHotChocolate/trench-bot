"use strict";
// The same as engine.py, for the browser. tests/luck.py checks that both give the same answers.
const BETS = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5], PROOF = 100, DRAWS = 1000, SEED = 7, SHARES = [0.01, 0.05, 0.1, 0.25], LEAST = 20;
const WINDOW = 3600; // seconds: with only one time per trade we don't know which were open together, so trades within an hour of the one before count as one decision
const NAMES = {
  percent: ["roi_pct", "profit_pct", "pnl_pct", "return_pct", "net_pnl_%", "profit_%", "pnl_%", "return_%", "roi_%", "net_p&l_%", "p&l_%", "gain_%", "change_%", "roi", "profit_percent", "return_percent", "percent"],
  ratio: ["profit_ratio", "return_ratio", "pnl_ratio", "returnpct", "return"],
  profit: ["pnl_sol", "net_pnl", "realized_pnl", "profit_abs", "net_profit", "pnl", "p&l", "profit_loss", "net_p&l_usd", "profit_usd", "pnl_usd", "profit_usdt", "profit"],
  stake: ["spent_sol", "stake_amount", "stake", "spent", "invested", "cost", "amount_in", "buy_amount", "size_usd", "notional", "position_size_value", "position_size"],
  opened: ["opened_at", "open_date", "entry_time", "entry_date", "open_time", "entrytime", "entry_timestamp", "opened", "buy_time", "date/time", "date_and_time", "date", "time", "timestamp"],
  closed: ["closed_at", "close_date", "exit_time", "exit_date", "close_time", "exittime", "exit_timestamp", "closed", "sell_time"],
  what: ["coin", "pair", "symbol", "mint", "token", "ticker", "asset", "market", "instrument"],
  who: ["bot", "strategy", "strategy_name", "enter_tag", "system", "trader"],
  number: ["trade_#", "trade_number", "trade_no"],
};
class CantRead extends Error {}

const plain = (text) => String(text).trim().toLowerCase().replace(/[\s().-]+/g, "_").replace(/_+/g, "_").replace(/^_+|_+$/g, "");
const sum = (a) => a.reduce((x, y) => x + y, 0), mean = (a) => sum(a) / a.length;

function toNumber(text) {
  if (typeof text === "number") return text;
  let s = String(text ?? "").trim().replaceAll("\u2212", "-");
  const minus = s.startsWith("(") && s.endsWith(")");
  s = s.replace(/[^0-9.,eE+-]/g, "");
  if (s.includes(",") && s.lastIndexOf(".") > s.lastIndexOf(",")) s = s.replaceAll(",", "");
  else if (s.includes(",")) s = /^[+-]?\d{1,3}(,\d{3})+$/.test(s) ? s.replaceAll(",", "") : s.replaceAll(".", "").replace(",", ".");
  const value = /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(s) ? Number(s) : NaN;
  return minus ? -value : value;
}

function toMoment(text) {
  const s = String(text ?? "").trim();
  if (/^\d{9,}(\.\d+)?$/.test(s)) {
    let t = Number(s);
    while (t > 1e11) t /= 1000;
    return t;
  }
  const m = /^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[T ]+(\d{1,2}):(\d{2})(?::(\d{2})(\.\d+)?)?)?\s*(Z|[+-]\d{2}:?\d{2})?/.exec(s);
  if (!m) return NaN;
  const [y, mo, d, h, mi, se] = m.slice(1, 7).map((x) => Number(x || 0)), date = new Date(Date.UTC(y, mo - 1, d, h, mi, se));
  if (date.getUTCMonth() !== mo - 1 || date.getUTCDate() !== d || h > 23 || mi > 59 || se > 59) return NaN;
  const t = date.getTime() / 1000 + Number(m[7] || 0), zone = (m[8] || "Z").replace(":", "");
  return zone === "Z" ? t : t - (zone[0] === "+" ? 1 : -1) * (Number(zone.slice(1, 3)) * 3600 + Number(zone.slice(3, 5)) * 60);
}

function cells(text, mark) {
  const rows = [[""]];
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i], row = rows[rows.length - 1];
    if (quoted) {
      if (c !== '"') row[row.length - 1] += c;
      else if (text[i + 1] === '"') { row[row.length - 1] += c; i++; } else quoted = false;
    } else if (c === '"' && row[row.length - 1] === "") quoted = true;
    else if (c === mark) row.push("");
    else if (c === "\n") rows.push([""]);
    else if (c !== "\r") row[row.length - 1] += c;
  }
  return rows;
}

function table(text) {
  text = text.replace(/^\ufeff/, "").trim();
  if (!text) throw new CantRead("That file is empty.");
  if (text[0] === "[" || text[0] === "{") {
    let found;
    try { found = JSON.parse(text); } catch { throw new CantRead("That looks like JSON, but it's broken."); }
    if (!Array.isArray(found)) found = found.strategy && typeof found.strategy === "object" ? Object.values(found.strategy).flatMap((s) => s.trades || []) : found.trades;
    if (!Array.isArray(found) || !found.every((r) => r && typeof r === "object" && !Array.isArray(r))) throw new CantRead("I found no list of trades in that JSON.");
    return found.map((r) => Object.fromEntries(Object.entries(r).map(([k, v]) => [plain(k), v])));
  }
  const first = text.split("\n", 1)[0], count = (c) => first.split(c).length, mark = [",", ";", "\t"].reduce((a, b) => (count(b) > count(a) ? b : a));
  const [head, ...rows] = cells(text, mark), names = head.map(plain);
  return rows.filter((r) => r.some((c) => c.trim())).map((r) => Object.fromEntries(names.slice(0, r.length).map((n, i) => [n, r[i]])));
}

function read(text, stake = null) {
  let rows = table(text);
  if (!rows.length) throw new CantRead("There are no trades in that file.");
  const has = new Set(rows.flatMap((r) => Object.keys(r))), column = {}, notes = [];
  for (const [kind, names] of Object.entries(NAMES)) column[kind] = names.find((n) => has.has(n)) ?? null;
  if (column.number && has.has("type")) {
    const last = new Map();
    for (const r of rows) {
      const number = String(r[column.number]), entry = String(r.type ?? "").toLowerCase().includes("entry");
      if (!last.has(number)) last.set(number, {});
      const trade = last.get(number);
      trade[entry ? "opened_at" : "closed_at"] = r[column.opened];
      if (!entry) for (const [k, v] of Object.entries(r)) if (k !== column.opened) trade[k] = v;
    }
    rows = [...last.values()].filter((t) => column.number in t);
    column.opened = "opened_at";
    column.closed = "closed_at";
    notes.push("two rows per trade, like TradingView writes them");
  }
  const { profit, stake: spent, percent, ratio } = column;
  let results;
  if (profit && (spent || stake)) {
    results = rows.map((r) => { const s = Math.abs(spent ? toNumber(r[spent]) : stake); return s > 0 ? (100 * toNumber(r[profit])) / s : NaN; });
    notes.push(`result = ${profit} / ${spent || `${stake} per trade`}`);
  } else if (percent) {
    results = rows.map((r) => toNumber(r[percent]));
    notes.push(`result = ${percent}, in percent`);
    if (rows.length >= LEAST && results.reduce((m, r) => (Number.isFinite(r) ? Math.max(m, Math.abs(r)) : m), results.some(Number.isFinite) ? 0 : 9) <= 1) notes.push("every result is below 1%. If 0.05 means 5% in your file, call that column profit_ratio");
  } else if (ratio) {
    results = rows.map((r) => 100 * toNumber(r[ratio]));
    notes.push(`result = ${ratio}, where 0.05 means 5%`);
  } else if (profit) throw new CantRead(`I found the profit (${profit}), but not how much went into each trade. Tell me the stake, or add a column called stake.`);
  else throw new CantRead(`I can't find the results. I need a column like roi_pct, or profit and stake. Yours are: ${[...has].sort().slice(0, 12).join(", ")}`);
  const good = results.flatMap((r, i) => (Number.isFinite(r) ? [i] : []));
  if (good.length < rows.length) notes.push(`${rows.length - good.length} rows without a result are left out`);
  if (!good.length) throw new CantRead("None of the rows has a result I can read.");
  const opened = good.map((i) => (column.opened ? toMoment(rows[i][column.opened]) : NaN)), closed = good.map((i) => (column.closed ? toMoment(rows[i][column.closed]) : NaN));
  const either = opened.map((o, k) => (Number.isFinite(o) ? o : closed[k])), timed = either.every(Number.isFinite);
  let begin, end, oneTime = false;
  if (timed) {
    begin = either;
    end = either.map((o, k) => (Number.isFinite(closed[k]) && closed[k] >= o ? closed[k] : o));
    oneTime = !opened.some((o, k) => Number.isFinite(o) && Number.isFinite(closed[k]));
  } else {
    begin = end = good.map((_, k) => k);
    notes.push("no times I can read, so I take the trades in the order of the file, one after the other");
  }
  const order = begin.map((_, k) => k).sort((a, b) => begin[a] - begin[b] || a - b);
  const orderedResult = order.map((k) => results[good[k]]), orderedBegin = order.map((k) => begin[k]);
  if (oneTime) {
    const nGroups = decisions(orderedResult, orderedBegin).length, nTrades = orderedResult.length;
    notes.push(`only one time per trade, so trades within an hour of each other count as one decision (${nGroups.toLocaleString("en-US")} ${nGroups === 1 ? "decision" : "decisions"} out of ${nTrades.toLocaleString("en-US")} ${nTrades === 1 ? "trade" : "trades"}). Give me the opening and the closing time and I can be exact`);
  }
  const name = (kind, other) => order.map((k) => (column[kind] ? String(rows[good[k]][column[kind]] || other) : other));
  return { result: orderedResult, opened: orderedBegin, closed: order.map((k) => end[k]), what: name("what", ""), who: name("who", "all"), notes, timed, one_time: oneTime };
}

function decisions(result, opened) {
  if (!result.length) return [];
  const out = [];
  let total = result[0], count = 1;
  for (let i = 1; i < result.length; i++) {
    if (opened[i] - opened[i - 1] > WINDOW) {
      out.push(total / count);
      total = result[i];
      count = 1;
    } else {
      total += result[i];
      count += 1;
    }
  }
  out.push(total / count);
  return out;
}

function gamble(bets, opened, closed, oneTime) {
  if (oneTime) {
    const grouped = decisions(bets, opened), seq = grouped.map((_, i) => i);
    return [grouped, gamblers(grouped, seq, seq)];
  }
  return [bets, gamblers(bets, opened, closed)];
}

function gamblers(result, opened, closed) {
  const events = [];
  result.forEach((_, i) => events.push([closed[i], closed[i] > opened[i] ? 1 : 3, i], [opened[i], 2, i]));
  events.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  let total = 0;
  for (const bet of BETS) {
    let free = 1;
    const stake = new Float64Array(result.length);
    for (const [, kind, i] of events) {
      if (kind === 2) {
        stake[i] = bet * free;
        free -= stake[i];
      } else free = Math.min(1e18, free + stake[i] * (1 + result[i] / 100));
    }
    total += free;
  }
  return total / BETS.length;
}

function noise(count, seed = SEED) {
  const out = new Float64Array(count);
  let a = seed | 0;
  for (let k = 0; k < count; k++) {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    out[k] = ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  return out;
}

function futures(result) {
  const n = Math.min(result.length, 1000), drawn = noise(DRAWS * n), out = [];
  for (let s = 0; s < SHARES.length; s++) out.push(future(result, SHARES[s], drawn, n)); // no map() here: the optimizer of Node 24.14 mixed up the rows
  return out;
}

function future(result, share, drawn, n) {
  const logs = new Float64Array(result.length), ends = new Float64Array(DRAWS);
  for (let k = 0; k < result.length; k++) logs[k] = Math.log(Math.max(1e-9, 1 + (share * result[k]) / 100));
  let halved = 0;
  for (let d = 0; d < DRAWS; d++) {
    let at = 0, low = 0;
    for (let k = 0; k < n; k++) {
      at += logs[Math.floor(drawn[d * n + k] * result.length)];
      if (at < low) low = at;
    }
    ends[d] = at;
    if (low <= Math.log(0.5)) halved++;
  }
  return { share, typical: 100 * (Math.exp(ends.sort()[DRAWS / 2]) - 1), halved: halved / DRAWS };
}

function stillNeeded(result, proof) {
  const goal = Math.log(proof * BETS.length);
  let best = Infinity;
  for (const bet of BETS) {
    const all = sum(result.map((r) => Math.log(Math.max(1e-9, 1 + (bet * r) / 100))));
    if (all > 1e-9) best = Math.min(best, Math.max(0, goal - all) / (all / result.length));
  }
  return Number.isFinite(best) ? Math.ceil(best) : null;
}

function spread(result, groups) {
  if (new Set(groups).size < LEAST) groups = result.map((_, i) => i);
  const sums = new Map(), m = mean(result);
  result.forEach((r, i) => sums.set(groups[i], (sums.get(groups[i]) || 0) + r - m));
  const k = sums.size;
  return Math.sqrt((sum([...sums.values()].map((s) => s * s)) * k) / Math.max(1, k - 1)) / result.length;
}

function odd({ result: r, opened, closed, what, who, timed }) {
  const n = r.length, found = [];
  if (n < LEAST) return found;
  const won = r.filter((x) => x > 0).length / n;
  if (!r.some((x) => x < 0)) found.push("Not a single trade lost. Nobody trades like that, so the losing ones are probably still open or missing.");
  else if (won > 0.9) found.push(`${(100 * won).toFixed(0)}% of the trades won. That often means that losing trades are kept open and aren't in the list, or that the test could see the future.`);
  if (timed && closed.some((c, i) => c > opened[i])) {
    const instant = r.filter((x, i) => closed[i] === opened[i] && x > 0).length;
    if (instant >= 0.1 * n) found.push(`${instant} winning trades were opened and closed in the same second. A real order needs time.`);
  }
  const copies = n - new Set(r.map((x, i) => JSON.stringify([opened[i], closed[i], what[i], who[i], x]))).size;
  if (timed && copies >= 3) found.push(`${copies} trades are in there twice.`);
  if (new Set(r).size <= 2 && n >= 50) found.push("There are only two different results. Real orders never fill at exactly the same price every time, so costs and slippage are probably missing.");
  return found;
}

function judge(t, tried = 1, most = 100) {
  const { result: r, opened, closed, what, who } = t, n = r.length, lowest = r.reduce((a, b) => Math.min(a, b));
  if (!(most > 0) || lowest < -most * 1.000001) throw new CantRead(`One trade lost ${(-lowest).toFixed(1)}%, so a trade can lose more than ${most}%. Tell me the most it can lose (with leverage that's more than 100%).`);
  const bets = r.map((x) => x * (100 / most));
  tried = Math.max(1, Math.floor(tried));
  const average = mean(r), error = spread(r, what), sorted = [...r].sort((a, b) => a - b), won = r.filter((x) => x > 0).length / n;
  const left = [];
  for (let k = 0, s = 0; k < n; k++) left[n - 1 - k] = s += sorted[k];
  const few = average > 0 ? left.findIndex((x, k) => k > 0 && k <= Math.max(3, Math.floor(n / 20)) && x <= 0) : -1;
  const [groupedBets, money] = gamble(bets, opened, closed, t.one_time), nDecisions = groupedBets.length, goal = PROOF * tried, half = Math.floor(n / 2), at = new Map();
  who.forEach((w, i) => (at.has(w) ? at.get(w).push(i) : at.set(w, [i])));
  const own = (list, idx) => idx.map((i) => list[i]);
  const each = [...at].map(([name, i]) => ({ name, trades: i.length, average: mean(own(r, i)), money: at.size > 1 ? gamble(own(bets, i), own(opened, i), own(closed, i), t.one_time)[1] : money }));
  each.sort((a, b) => (a.trades < LEAST) - (b.trades < LEAST) || Math.floor(b.money * 1e9 + 0.5) - Math.floor(a.money * 1e9 + 0.5) || (a.name < b.name ? -1 : 1));
  const verdict = nDecisions < LEAST ? "few" : average <= 0 ? "loses" : money >= goal ? "real" : money * 5 >= goal ? "close" : "luck";
  return { verdict, trades: n, decisions: nDecisions, things: new Set(what).size, won, average, low: average - 1.96 * error, high: average + 1.96 * error, typical: sorted[Math.floor(n / 2)], best: sorted[n - 1], worst: sorted[0],
    without_best: n > 1 ? left[1] / (n - 1) : 0, few: few < 0 ? null : few, first_half: half ? mean(r.slice(0, half)) : average, second_half: mean(r.slice(half)), money, goal, tried,
    most, needed: average > 0 ? stillNeeded(groupedBets, goal) : null, futures: futures(r), who: each, odd: odd(t), notes: t.notes };
}

function roundAbs(v, d = 1) {
  const s = 10 ** d, a = Math.abs(v), f = a * s, k = Math.floor(f);
  const tie = d === 0 ? a % 1 === 0.5 : d === 1 && Math.abs((a * 4) % 2) === 1 && f - k === 0.5;
  return tie ? (k % 2 === 0 ? k : k + 1) / s : Number(a.toFixed(d));
}
const fmtNum = (v, d = 1, comma = true) => `${v < 0 ? "-" : ""}${comma ? roundAbs(v, d).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) : roundAbs(v, d).toFixed(d)}`;
const fmtSigned = (v) => `${v < 0 ? "-" : "+"}${roundAbs(v, 1).toFixed(1)}`;

function words(j) {
  const signed = fmtSigned, whole = (v) => fmtNum(v, 0), chance = j.money / j.tried, many = j.tried > 1 ? ` after ${j.tried} tries` : "";
  if (j.verdict === "few") {
    if (j.decisions < j.trades) return ["Too few trades", `${whole(j.decisions)} ${j.decisions === 1 ? "decision" : "decisions"} out of ${whole(j.trades)} trades ${j.decisions === 1 ? "says" : "say"} nothing, good or bad. Come back with at least ${LEAST}, better a few hundred.`];
    return ["Too few trades", `${j.trades} trades say nothing, good or bad. Come back with at least ${LEAST}, better a few hundred.`];
  }
  if (j.verdict === "loses") return ["It loses money", `${signed(j.average)}% per trade on average.${j.high > 0 ? " It could still be bad luck, the range goes above zero." : " And that's no bad luck, the whole range is below zero."}`];
  if (j.verdict === "real") return ["That's not luck", `Without a real edge you'd get this far at most once in ${whole(Math.min(chance, 1e6))} times${many}. It only counts if the prices, the fees and the delays in these trades were real, and markets change.`];
  const unit = j.decisions < j.trades ? "decisions" : "trades";
  let more = j.needed ? ` About ${j.needed.toLocaleString("en-US")} more ${unit} like these would be proof.` : " With results like these it would never become a proof, because the losses eat the wins.";
  if (j.worst > -j.most / 4) more += ` It would go faster with a real limit: I assume that one trade can lose ${j.most}%, and your worst one lost ${fmtNum(Math.max(0, -j.worst), 1, false)}%.`;
  if (j.verdict === "close") return ["Good sign, but no proof", `Without any edge you'd get this far at most once in ${whole(chance)} times${many}, and I want ${PROOF}.${more}`];
  const why = j.money <= 1.05 ? "A gambler who followed these trades would have made nothing, although the average is above zero."
    : chance <= 1.05 ? `With ${j.tried.toLocaleString("en-US")} tries one gets this far anyway, also without any edge.`
      : `Without any edge you'd still get this far up to once in ${fmtNum(chance, 1)} times${many}, and I want ${PROOF}.`;
  return ["This could be luck", why + more];
}

// The exam: six gates between a bot and real money, for a list of trades. road/exam.py does exactly the same, a test compares them
const ENOUGH = 50, LUCKY = 3, WORSE = 2, DAYS = 14;
const NEXT = [
  "Let it trade more often, or for longer. With so few trades even a coin flip looks like a genius.",
  "It doesn't make money, or it stopped making any. Find out what has changed before you put more into it.",
  "A few lucky trades carry everything. That can happen again, or never. Find out what those trades have in common before you trust it.",
  "It only works if every order is fast and every price is perfect. Real ones aren't. It needs a bigger edge, or it has to hold longer.",
  "It looks good, and it can still be luck. More trades decide that, not more tuning.",
  `Now it has to do the same live, on paper or with fake money, on ${DAYS} different days.`];
const signed = (v) => `${fmtSigned(v)}%`;

function exam(t, tried = 1, live = false, most = 100) {
  const r = t.result, n = r.length, average = mean(r), later = mean(r.slice(Math.floor(n / 2))), goal = PROOF * Math.max(1, Math.floor(tried));
  const rest = n > LUCKY ? mean([...r].sort((a, b) => a - b).slice(0, -LUCKY)) : 0, worse = mean(r.map((x) => x - WORSE)), [grouped, money] = gamble(r.map((x) => (x * 100) / most), t.opened, t.closed, t.one_time);
  const count = (v) => v.toLocaleString("en-US"), decisionsCount = grouped.length, days = !live ? null : t.timed ? new Set(t.opened.map((s) => Math.floor(s / 86400))).size : 0;
  const gate1 = decisionsCount < n ? `${count(decisionsCount)} ${decisionsCount === 1 ? "decision" : "decisions"} out of ${count(n)} trades (it takes ${ENOUGH})` : `${count(n)} (it takes ${ENOUGH})`;
  const gates = [
    ["Enough trades", decisionsCount >= ENOUGH, gate1],
    ["Still wins in the later half", average > 0 && later > 0, `${signed(average)} per trade, ${signed(later)} in the later half`],
    [`Still wins without its best ${LUCKY}`, rest > 0, n > LUCKY ? signed(rest) : "not enough trades"],
    ["Survives a bad day", worse > 0, `${signed(worse)} with late orders and worse prices`],
    ["Can't be luck", money >= goal && average > 0, `a gambler made ${fmtNum(money, 1)} out of 1 (it takes ${count(goal)})`],
    ["Did it live", days === null ? null : days >= DAYS && n >= ENOUGH, days === null ? "a backtest can't show that" : `on ${days} different day${days === 1 ? "" : "s"} (it takes ${DAYS})`],
  ].map(([name, passed, seen]) => ({ name, passed, seen }));
  const passed = gates.filter((g) => g.passed === true).length;
  return { gates, passed, ready: passed === gates.length, next: passed === gates.length ? null : NEXT[gates.findIndex((g) => !g.passed)] };
}

if (typeof module !== "undefined") module.exports = { exam, BETS, PROOF, WINDOW, CantRead, read, decisions, gamblers, noise, futures, judge, words, toNumber, toMoment };
