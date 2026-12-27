"use strict";
/* Trench Bot desktop app. Talks to Python only through window.pywebview.api (ui/desktop_api.py).
   Every dynamic string goes through esc(): coin names and symbols come from the chain and are untrusted. */

const MINUS = "−";
const DASH = "—";
const DAY = 86_400_000;
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const state = {
  view: "overview",
  status: null,
  range: load("range", "all"),
  tradeFilter: "all",
  thinkFilter: "all",
  radarOrder: "danger",
  mode: load("mode", "paper"),
  drawer: null,
  sorts: {},
  cache: {},
  last: {},
  startingSince: 0,
  confirmStop: 0,
  hoverX: null,
  chart: null,
};

function load(key, fallback) { try { return localStorage.getItem("trench." + key) || fallback; } catch { return fallback; } }
function save(key, value) { try { localStorage.setItem("trench." + key, value); } catch { /* storage unavailable */ } }

/* ------------------------------------------------------------------ bridge */

const ready = new Promise((resolve) => {
  const ok = () => window.pywebview && window.pywebview.api && typeof window.pywebview.api.status === "function";
  if (ok()) return resolve();
  window.addEventListener("pywebviewready", () => resolve(), { once: true });
  const poll = setInterval(() => { if (ok()) { clearInterval(poll); resolve(); } }, 100);
});

async function call(name, ...args) {
  await ready;
  try {
    const result = await window.pywebview.api[name](...args);
    return result || { error: "empty response" };
  } catch (err) {
    return { error: String((err && err.message) || err) };
  }
}

/* ------------------------------------------------------------------ formatting */

function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const tone = (v) => (!isNum(v) ? "" : v > 0 ? "pos" : v < 0 ? "neg" : "");
function digitsFor(v) { const a = Math.abs(v); return a >= 100 ? 2 : a >= 1 ? 3 : a >= 0.001 || a === 0 ? 4 : 6; }

function sol(v, { signed = false, unit = true, digits } = {}) {
  if (!isNum(v)) return DASH;
  const d = digits ?? digitsFor(v);
  const r = Number(v.toFixed(d));
  const body = Math.abs(r).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  const s = r < 0 ? MINUS : signed && r > 0 ? "+" : "";
  return `${s}${body}${unit ? " SOL" : ""}`;
}
function usd(v) {
  if (!isNum(v)) return DASH;
  const body = Math.abs(v).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  return `${v < 0 ? MINUS : ""}$${body}`;
}
function pct(v, { signed = true, digits = 1 } = {}) {
  if (!isNum(v)) return DASH;
  const r = Number(v.toFixed(digits));
  return `${r < 0 ? MINUS : signed && r > 0 ? "+" : ""}${Math.abs(r).toFixed(digits)}%`;
}
function num(v, digits = 0) {
  if (!isNum(v)) return DASH;
  return v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}
function compact(v) {
  if (!isNum(v)) return DASH;
  if (Math.abs(v) >= 1e6) return `${(v / 1e6).toFixed(1).replace(/\.0$/, "")}M`;
  if (Math.abs(v) >= 1e4) return `${(v / 1e3).toFixed(1).replace(/\.0$/, "")}k`;
  return num(v);
}
function clock(ms, { seconds = false } = {}) {
  if (!ms) return DASH;
  const d = new Date(ms);
  const time = d.toLocaleTimeString("en-GB", seconds ? { hour: "2-digit", minute: "2-digit", second: "2-digit" } : { hour: "2-digit", minute: "2-digit" });
  if (d.toDateString() === new Date().toDateString()) return time;
  return `${d.toLocaleDateString("en-US", { month: "short", day: "numeric" })}, ${time}`;
}
function dur(s) {
  if (!isNum(s)) return DASH;
  s = Math.max(0, s);
  if (s < 60) return `${Math.round(s)}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${String(Math.round(s % 60)).padStart(2, "0")}s`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ${String(Math.floor((s % 3600) / 60)).padStart(2, "0")}m`;
  return `${Math.floor(s / 86400)}d ${Math.floor((s % 86400) / 3600)}h`;
}
function human(key) {
  const s = String(key).replace(/_/g, " ").replace(/\bsol\b/gi, "SOL").replace(/\bpct\b/gi, "%").replace(/\btp(\d)\b/gi, "take-profit $1");
  return s.charAt(0).toUpperCase() + s.slice(1);
}
function plainValue(v) {
  if (typeof v === "boolean") return v ? "Yes" : "No";
  if (isNum(v)) return Number.isInteger(v) ? num(v) : num(v, Math.abs(v) >= 100 ? 1 : Math.abs(v) >= 1 ? 2 : 3);
  if (v == null || v === "") return DASH;
  if (typeof v === "object") return Array.isArray(v) ? v.map(plainValue).join(", ") : JSON.stringify(v);
  return String(v);
}

function icon(id) { return `<svg aria-hidden="true"><use href="#i-${id}"/></svg>`; }

function put(el, html) {
  if (el && el._html !== html) { el.innerHTML = html; el._html = html; }
}

const LOADING = `<p class="skeleton">Loading</p>`;

function emptyNote(title, body) {
  return `<div class="empty"><strong>${esc(title)}</strong>${esc(body)}</div>`;
}

/* ------------------------------------------------------------------ tables */

function sortArrow(dir) {
  return `<svg class="sort-arrow ${dir}" viewBox="0 0 10 10" aria-hidden="true"><path d="M2.5 3.75 5 6.25l2.5-2.5"/></svg>`;
}

function table(key, cols, rows, opts = {}) {
  const sort = state.sorts[key] || opts.sort || null;
  const list = rows.slice();
  if (sort) {
    const col = cols.find((c) => c.key === sort.key);
    const get = col && (col.sortValue || ((r) => r[col.key]));
    if (get) {
      list.sort((a, b) => {
        const x = get(a);
        const y = get(b);
        if (x == null && y == null) return 0;
        if (x == null) return 1;
        if (y == null) return -1;
        return (x < y ? -1 : x > y ? 1 : 0) * (sort.dir === "asc" ? 1 : -1);
      });
    }
  }
  const head = cols.map((c) => {
    const active = sort && sort.key === c.key;
    const aria = active ? (sort.dir === "asc" ? "ascending" : "descending") : "none";
    const label = opts.sortable === false || c.sortable === false
      ? esc(c.label)
      : `<button class="th-sort" data-table="${key}" data-sort="${c.key}">${esc(c.label)}${active ? sortArrow(sort.dir) : ""}</button>`;
    return `<th class="${c.num ? "num" : ""}" aria-sort="${aria}"${c.title ? ` title="${esc(c.title)}"` : ""}>${label}</th>`;
  }).join("");
  const body = list.map((r) => {
    const cells = cols.map((c) => `<td class="${c.num ? "num " : ""}${c.cls || ""}">${c.render ? c.render(r) : esc(r[c.key])}</td>`).join("");
    return `<tr ${opts.rowAttrs ? opts.rowAttrs(r) : ""}>${cells}</tr>`;
  }).join("");
  return `<table class="${opts.compact ? "compact" : ""}"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

function rowOpen(kind, id) {
  const active = state.drawer && state.drawer.kind === kind && state.drawer.id === id;
  return `class="clickable${active ? " active" : ""}" data-open="${kind}" data-id="${esc(id)}" tabindex="0"`;
}

function spark(series, w = 72, h = 24) {
  if (!series || series.length < 2) return `<svg class="spark" viewBox="0 0 ${w} ${h}" aria-hidden="true"><path d="M1 ${h / 2}H${w - 1}" stroke="#31363c"/></svg>`;
  const ys = series.map((p) => p[1]);
  let lo = Math.min(0, ...ys);
  let hi = Math.max(0, ...ys);
  if (hi - lo < 1e-9) { hi += 1; lo -= 1; }
  const x = (i) => 1 + (i / (series.length - 1)) * (w - 2);
  const y = (v) => 2 + ((hi - v) / (hi - lo)) * (h - 4);
  let d = `M${x(0).toFixed(1)} ${y(ys[0]).toFixed(1)}`;
  for (let i = 1; i < ys.length; i++) d += `H${x(i).toFixed(1)}V${y(ys[i]).toFixed(1)}`;
  const color = ys[ys.length - 1] >= 0 ? "var(--pos)" : "var(--neg)";
  return `<svg class="spark" viewBox="0 0 ${w} ${h}" aria-hidden="true"><path d="M1 ${y(0).toFixed(1)}H${w - 1}" stroke="#24282d"/><path d="${d}" stroke="${color}"/></svg>`;
}

function meter(met, total) {
  let cells = "";
  for (let i = 0; i < total; i++) cells += `<i class="${i < met ? "on" : ""}"></i>`;
  return `<span class="meter" aria-hidden="true">${cells}</span>`;
}

function bar(fraction, cls = "", mark = null) {
  const f = Math.max(0, Math.min(1, isNum(fraction) ? fraction : 0));
  return `<span class="bar"><i class="${cls}" style="width:${(f * 100).toFixed(1)}%"></i>${isNum(mark) ? `<b style="left:${(mark * 100).toFixed(1)}%"></b>` : ""}</span>`;
}

const STATUS_LABEL = {
  OPEN: "Open", PARTIAL: "Partly sold", AWAITING_PUMPSWAP: "Graduated, holding",
  CLOSED_TP: "Closed", CLOSED_SL: "Closed", CLOSED_TIME: "Closed", CLOSED_ANTIRUG: "Closed", CLOSED_MIRROR: "Closed",
  REVERTED_ENTRY: "Entry reverted",
};
function tradeStatus(t) {
  const label = STATUS_LABEL[t.status] || human(t.status.toLowerCase());
  const cls = t.status === "REVERTED_ENTRY" || t.status === "AWAITING_PUMPSWAP" ? "wait" : t.closed ? "off" : "ok";
  return `<span class="badge ${cls}">${esc(label)}</span>`;
}

/* ------------------------------------------------------------------ status & controls */

async function refreshStatus() {
  const s = await call("status");
  if (s.error) return;
  state.status = s;
  if (s.running) state.startingSince = 0;
  renderStatus();
}

function renderStatus() {
  const s = state.status;
  if (!s) return;
  const starting = !s.running && state.startingSince && Date.now() - state.startingSince < 30_000;
  let dot = "";
  let label = "Stopped";
  let detail = "Start it to resume paper trading. Everything learned so far is kept.";
  if (starting) {
    dot = "paused"; label = "Starting"; detail = "Bringing up the market feed, signal workers, engine and trainer.";
  } else if (s.running && s.safe_mode) {
    dot = "bad"; label = "Safe mode"; detail = s.safe_reason || "New entries stopped after repeated simulation drift. Open positions are still managed.";
  } else if (s.running && s.paused) {
    dot = "paused"; label = "Entries paused"; detail = `Open positions are still managed. Up ${dur(s.uptime_s)}.`;
  } else if (s.running) {
    dot = "on"; label = "Running";
    const procs = s.processes_total ? `${s.processes_ok} of ${s.processes_total} healthy` : "processes starting";
    const mk = s.market;
    const market = mk && isNum(mk.roi) ? ` · Market ${mk.label} (${mk.roi > 0 ? "+" : ""}${num(mk.roi, 1)}%, last 2 h)` : "";
    const cm = s.compete;
    const compete = cm ? ` · Compete match: ${dur(Math.max(0, cm.ends - Date.now() / 1000))} left, ${cm.leader || "nobody"} leads` : "";
    detail = `Up ${dur(s.uptime_s)} · ${procs}${market}${compete}`;
  }
  $("#state-dot").className = `dot ${dot}`;
  $("#state-label").textContent = label;
  $("#state-detail").textContent = detail;

  const counts = s.counts || {};
  const setCount = (key, value, attention = false) => {
    const el = $(`[data-count="${key}"]`);
    el.textContent = value ? String(value) : "";
    el.classList.toggle("attention", attention);
  };
  setCount("bots", counts.bots);
  setCount("trades", counts.trades ? `${counts.trades} open` : "");
  setCount("coins", s.running ? counts.coins : "");
  setCount("radar", s.running && counts.radar ? `${counts.radar} ringing` : "");
  setCount("health", counts.alerts ? `${counts.alerts} alert${counts.alerts > 1 ? "s" : ""}` : "", counts.alerts > 0);
  const competeCount = $(`[data-count="compete"]`);
  if (competeCount) { competeCount.textContent = s.compete ? "LIVE" : ""; competeCount.classList.toggle("live", !!s.compete); }

  let controls;
  if (!s.running) {
    controls = `<button class="btn primary grow" data-control="start"${starting ? " disabled" : ""}>${icon("play")}Start bot</button>`;
  } else {
    const confirming = Date.now() - state.confirmStop < 5000;
    const pause = s.paused
      ? `<button class="btn grow" data-control="resume">${icon("play")}Resume entries</button>`
      : `<button class="btn grow" data-control="pause">${icon("pause")}Pause entries</button>`;
    controls = `${pause}<button class="btn ${confirming ? "danger-confirm" : ""}" data-control="stop">${icon("stop")}${confirming ? "Confirm stop" : "Stop"}</button>`;
  }
  put($("#controls"), controls);
  $("#mode-note").textContent = "Paper mode. No SOL is spent.";
}

let msgTimer = 0;
function flash(message) {
  const el = $("#control-msg");
  el.textContent = message || "";
  clearTimeout(msgTimer);
  msgTimer = setTimeout(() => { el.textContent = ""; }, 9000);
}

async function control(action) {
  if (action === "stop" && Date.now() - state.confirmStop > 5000) {
    state.confirmStop = Date.now();
    renderStatus();
    setTimeout(renderStatus, 5100);
    return;
  }
  state.confirmStop = 0;
  if (action === "start") state.startingSince = Date.now();
  renderStatus();
  const r = await call("control", action);
  flash(r.error ? `Could not ${action}: ${r.error}` : r.message);
  setTimeout(refreshStatus, 400);
}

/* ------------------------------------------------------------------ overview */

const RANGE_LABEL = { "1d": "past 24 hours", "1w": "past week", "1m": "past 30 days", all: "all time" };

function buildLine(series, range) {
  const now = Date.now();
  const spans = { "1d": DAY, "1w": 7 * DAY, "1m": 30 * DAY };
  const start = range in spans ? now - spans[range] : (series.length ? series[0][0] - 1 : now - DAY);
  let base = 0;
  const closes = [];
  for (const [t, v] of series) { if (t < start) base = v; else closes.push([t, v]); }
  const points = [[start, base]];
  let prev = base;
  for (const [t, v] of closes) { points.push([t, prev], [t, v]); prev = v; }
  const end = Math.max(now, points[points.length - 1][0] + 1);
  points.push([end, prev]);
  return { start, end, base, last: prev, points, closes };
}

function valueAt(line, t) {
  let v = line.base;
  for (const [ct, cv] of line.closes) { if (ct <= t) v = cv; else break; }
  return v;
}

function setHeadline(value, change, label) {
  put($("#ov-total"), `${esc(sol(value, { signed: true, unit: false }))}<span class="unit">SOL</span>`);
  const ch = $("#ov-change");
  ch.textContent = sol(change, { signed: true });
  ch.className = tone(change);
  $("#ov-change-label").textContent = label;
}

function drawChart() {
  const ov = state.cache.overview;
  const el = $("#ov-chart");
  if (!ov) return;
  const series = ov.series || [];
  if (!series.length) {
    state.chart = null;
    const running = state.status && state.status.running;
    put(el, `<div class="chart-empty"><strong>No closed paper trades yet</strong><span>${running
      ? "The bots are watching the market. A trade opens only when a coin passes a bot's entry rules and the safety checks, and the line starts at the first close."
      : "Start the bot from the sidebar. Paper trading costs nothing, and the line starts at the first closed trade."}</span></div>`);
    return;
  }
  const w = Math.max(200, el.clientWidth);
  const h = Math.max(120, el.clientHeight);
  const line = buildLine(series, state.range);
  const padT = 10, padB = 24, padR = 72;
  const vals = line.points.map((p) => p[1]);
  let lo = Math.min(...vals);
  let hi = Math.max(...vals);
  if (hi - lo < 1e-9) { const pad = Math.max(0.01, Math.abs(hi) * 0.1); hi += pad; lo -= pad; }
  const span = hi - lo;
  hi += span * 0.08; lo -= span * 0.08;
  const plotW = w - padR;
  const x = (t) => ((t - line.start) / (line.end - line.start)) * plotW;
  const y = (v) => padT + ((hi - v) / (hi - lo)) * (h - padT - padB);
  let d = "";
  line.points.forEach(([t, v], i) => { d += `${i ? "L" : "M"}${x(t).toFixed(1)} ${y(v).toFixed(1)}`; });
  const color = line.last >= line.base ? "var(--pos)" : "var(--neg)";
  const fmtAxis = (t) => {
    const dd = new Date(t);
    return state.range === "1d"
      ? dd.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })
      : dd.toLocaleDateString("en-US", { month: "short", day: "numeric" });
  };
  const top = y(hi - span * 0.08);
  const bottom = y(lo + span * 0.08);
  const svg = `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
    <line class="grid" x1="0" x2="${plotW}" y1="${top.toFixed(1)}" y2="${top.toFixed(1)}"/>
    <line class="grid" x1="0" x2="${plotW}" y1="${bottom.toFixed(1)}" y2="${bottom.toFixed(1)}"/>
    <line class="zero" x1="0" x2="${plotW}" y1="${y(line.base).toFixed(1)}" y2="${y(line.base).toFixed(1)}"/>
    <text class="axis-label" x="${w}" y="${(top + 4).toFixed(1)}" text-anchor="end">${esc(sol(hi - span * 0.08, { signed: true, unit: false }))}</text>
    <text class="axis-label" x="${w}" y="${(bottom + 4).toFixed(1)}" text-anchor="end">${esc(sol(lo + span * 0.08, { signed: true, unit: false }))}</text>
    <text class="axis-label" x="0" y="${h - 4}">${esc(fmtAxis(line.start))}</text>
    <text class="axis-label" x="${plotW}" y="${h - 4}" text-anchor="end">${esc(line.end - Date.now() < 60_000 ? "Now" : fmtAxis(line.end))}</text>
    <path d="${d}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
    <g id="chart-cursor" visibility="hidden"><line class="cursor" x1="0" x2="0" y1="${padT}" y2="${h - padB}"/><circle r="4" fill="${color}" stroke="var(--bg)" stroke-width="2"/></g>
  </svg>`;
  state.chart = { line, x, y, plotW, w, h };
  put(el, svg);
  if (state.hoverX != null) hoverChart(state.hoverX);
}

function hoverChart(px) {
  const c = state.chart;
  if (!c) return;
  const cx = Math.max(0, Math.min(c.plotW, px));
  const t = c.line.start + (cx / c.plotW) * (c.line.end - c.line.start);
  const v = valueAt(c.line, t);
  const g = $("#chart-cursor");
  if (!g) return;
  g.setAttribute("visibility", "visible");
  const ln = g.querySelector("line");
  ln.setAttribute("x1", cx); ln.setAttribute("x2", cx);
  const dot = g.querySelector("circle");
  dot.setAttribute("cx", cx); dot.setAttribute("cy", c.y(v));
  setHeadline(v, v - c.line.base, `at ${clock(t)}`);
}

function endHover() {
  state.hoverX = null;
  const g = $("#chart-cursor");
  if (g) g.setAttribute("visibility", "hidden");
  renderHeadline();
}

function renderHeadline() {
  const ov = state.cache.overview;
  if (!ov) return;
  if (state.range === "all") {
    setHeadline(ov.total_sol, ov.today_sol, "today");
  } else {
    const line = buildLine(ov.series || [], state.range);
    setHeadline(ov.total_sol, line.last - line.base, RANGE_LABEL[state.range]);
  }
  const usdRate = state.status && state.status.sol_usd;
  const round = ov.wallet_round;
  const roundText = round ? ` · wallet round ${round.epoch}: ${sol(round.equity_sol)} of ${sol(round.start_sol)} (${sol(round.change_sol, { signed: true })})` : "";
  const fromText = ov.since_ms ? `since you cleared the overview on ${new Date(ov.since_ms).toLocaleString("en-US", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })} (earlier periods are saved in Settings)` : "since the start";
  const cm = ov.compete && ov.compete.trades ? ` · compete matches ${sol(ov.compete.net_sol, { signed: true })} over ${num(ov.compete.trades)} trades, kept apart (see Compete)` : "";
  $("#ov-caption").textContent = `Paper training profit across all bots ${fromText}, after every fee${isNum(usdRate) && ov.total_sol ? ` · about ${usd(ov.total_sol * usdRate)}` : ""}${roundText}${cm}`;
  const since = ov.since_ms ? new Date(ov.since_ms).toLocaleString("en-US", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : "";
  put($("#ov-reset"), `<button class="btn small" data-ov-clear="1" data-label="Reset total">Reset total</button>${ov.since_ms
    ? `<button class="btn small" data-ov-revert="1">Undo reset</button><span class="faint">Counting since ${esc(since)}. Earlier periods are kept in Settings.</span>`
    : `<span class="faint">Starts the total from zero. Nothing is deleted and you can undo it.</span>`}`);
}

/* ------------------------------------------------------------------ overview: each bot in depth */

const TIER_LABEL = { star: "Star: bigger stake", weak: "Reduced stake", drainer: "Sits out: drained the wallet", normal: "" };

function renderBotDepth(ov) {
  const bots = ov.bots_detail || [];
  if (!bots.length) {
    put($("#ov-pbars"), emptyNote("No closed trades in this period", "Each bot shows up here after its first closed trade."));
    put($("#ov-bots"), "");
    $("#ov-bots-meta").textContent = "";
    return;
  }
  // profit by bot: ranked, diverging from zero (position carries the sign; color repeats it)
  const max = Math.max(1e-9, ...bots.map((b) => Math.abs(b.net_sol)));
  put($("#ov-pbars"), `<ol class="pbars">${bots.map((b) => {
    const w = (Math.abs(b.net_sol) / max) * 50;
    const pos = b.net_sol >= 0;
    const tip = `${b.bot_id}: ${sol(b.net_sol, { signed: true })} over ${b.trades} trades, ${b.win_rate == null ? "" : `won ${pct(b.win_rate * 100, { signed: false, digits: 0 })}`}`;
    return `<li class="pbar" data-jump="${esc(b.bot_id)}" data-tip="${esc(tip)}" tabindex="0"><span class="pbar-name">${esc(b.bot_id)}${b.tier && b.tier !== "normal" ? `<i class="tier tier-${esc(b.tier)}" title="${esc(TIER_LABEL[b.tier] || "")}"></i>` : ""}</span>
      <span class="pbar-track"><i class="pbar-fill ${pos ? "pos" : "neg"}" style="${pos ? "left" : "right"}:50%;width:${w.toFixed(2)}%"></i></span>
      <span class="pbar-val">${esc(sol(b.net_sol, { signed: true, unit: false }))}</span></li>`;
  }).join("")}</ol>`);
  // small multiples: one shared scale for time and SOL, so the cards compare honestly
  const t0 = Math.min(...bots.map((b) => (b.series[0] || [Date.now()])[0]));
  const t1 = Date.now();
  let lo = Math.min(0, ...bots.flatMap((b) => b.series.map((p) => p[1])));
  let hi = Math.max(0, ...bots.flatMap((b) => b.series.map((p) => p[1])));
  if (hi - lo < 1e-6) { hi += 0.01; lo -= 0.01; }
  const scale = { t0, t1: Math.max(t1, t0 + 1), lo, hi };
  state.botScale = scale;
  $("#ov-bots-meta").textContent = `training trades only · every chart shares one scale (${sol(lo, { signed: true })} to ${sol(hi, { signed: true })}) · click a card for the full record`;
  put($("#ov-bots"), `<div class="bot-grid">${bots.map((b) => botCard(b, scale)).join("")}</div>`);
}

function botChart(b, s) {
  const W = 320, H = 96, padT = 6, padB = 6, padR = 4;
  const x = (t) => ((t - s.t0) / (s.t1 - s.t0)) * (W - padR);
  const y = (v) => padT + ((s.hi - v) / (s.hi - s.lo)) * (H - padT - padB);
  const pts = b.series;
  if (!pts.length) return "";
  let d = `M${x(pts[0][0]).toFixed(1)} ${y(pts[0][1]).toFixed(1)}`;
  for (let i = 1; i < pts.length; i++) d += `H${x(pts[i][0]).toFixed(1)}V${y(pts[i][1]).toFixed(1)}`;
  const endX = x(pts[pts.length - 1][0]);
  const nowX = x(s.t1);
  d += `H${nowX.toFixed(1)}`;
  const y0 = y(0);
  const area = `${d}V${y0.toFixed(1)}H${x(pts[0][0]).toFixed(1)}Z`;
  const last = pts[pts.length - 1][1];
  const color = last >= 0 ? "var(--pos)" : "var(--neg)";
  const id = esc(b.bot_id);
  return `<svg class="bot-chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" data-bot="${id}" role="img" aria-label="${id} cumulative profit, now ${esc(sol(last, { signed: true }))}">
    <defs><clipPath id="up-${id}"><rect x="0" y="0" width="${W}" height="${y0.toFixed(1)}"/></clipPath><clipPath id="dn-${id}"><rect x="0" y="${y0.toFixed(1)}" width="${W}" height="${(H - y0).toFixed(1)}"/></clipPath></defs>
    <path d="${area}" fill="var(--pos)" fill-opacity="0.12" clip-path="url(#up-${id})"/>
    <path d="${area}" fill="var(--neg)" fill-opacity="0.12" clip-path="url(#dn-${id})"/>
    <line class="zero-line" x1="0" x2="${W}" y1="${y0.toFixed(1)}" y2="${y0.toFixed(1)}"/>
    <path d="${d}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>
    <circle cx="${endX.toFixed(1)}" cy="${y(last).toFixed(1)}" r="4" fill="${color}" stroke="var(--panel)" stroke-width="2" vector-effect="non-scaling-stroke"/>
    <g class="bot-cursor" visibility="hidden"><line x1="0" x2="0" y1="0" y2="${H}" vector-effect="non-scaling-stroke"/></g>
  </svg>`;
}

function botCard(b, scale) {
  const money = (v) => (v == null ? DASH : esc(sol(v, { signed: true, unit: false })));
  const stats = [
    ["Trades", `${num(b.trades)}<small>${num(b.wins)} won</small>`],
    ["Win rate", b.win_rate == null ? DASH : pct(b.win_rate * 100, { signed: false, digits: 0 })],
    ["Average win", money(b.avg_win_sol)],
    ["Average loss", money(b.avg_loss_sol)],
    ["Profit factor", b.profit_factor == null ? DASH : num(b.profit_factor, 2)],
    ["Worst drawdown", b.max_dd_sol ? money(-b.max_dd_sol) : DASH],
    ["Best / worst", `${money(b.best_sol)}<small>${money(b.worst_sol)}</small>`],
    ["Last 24 h", money(b.day_sol)],
  ].map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${v}</dd></div>`).join("");
  const exitMax = Math.max(1e-9, ...b.exits.map((e) => Math.abs(e.net_sol)));
  const exits = b.exits.slice(0, 5).map((e) => {
    const w = (Math.abs(e.net_sol) / exitMax) * 50;
    const pos = e.net_sol >= 0;
    return `<li data-tip="${esc(`${e.group}: ${e.trades} trades, ${sol(e.net_sol, { signed: true })}`)}"><span class="ex-name">${esc(e.group)} <span class="faint">${num(e.trades)}</span></span>
      <span class="pbar-track thin"><i class="pbar-fill ${pos ? "pos" : "neg"}" style="${pos ? "left" : "right"}:50%;width:${w.toFixed(2)}%"></i></span>
      <span class="pbar-val">${money(e.net_sol)}</span></li>`;
  }).join("");
  const tier = b.tier && b.tier !== "normal" ? `<span class="badge ${b.tier === "star" ? "ok" : b.tier === "drainer" ? "bad" : "wait"}">${esc(TIER_LABEL[b.tier])}</span>` : "";
  const entry = b.avg_entry == null ? "" : ` · buys at ${num(b.avg_entry, 0)}% on average`;
  return `<article class="bot-card" id="bot-card-${esc(b.bot_id)}" data-open="bot" data-id="${esc(b.bot_id)}" tabindex="0">
    <header><div><strong>${esc(b.bot_id)}</strong><span class="faint"> ${esc(b.strategy || "")}${b.alive ? "" : " · retired"}${entry}</span></div>
      <span class="bot-net ${tone(b.net_sol)}">${esc(sol(b.net_sol, { signed: true }))}</span></header>
    ${tier ? `<div class="bot-tier">${tier}${b.stake_sol ? `<span class="faint">stake ${num(b.stake_sol, 2)} SOL</span>` : ""}</div>` : ""}
    ${botChart(b, scale)}
    <dl class="bot-stats">${stats}</dl>
    <div class="bot-exits"><div class="faint">Where the money came from and went</div><ol>${exits}</ol></div>
  </article>`;
}

function botHover(ev) {
  const svg = ev.target.closest && ev.target.closest(".bot-chart");
  const tip = $("#viz-tip");
  if (!tip) return;
  if (svg) {
    const ov = state.cache.overview;
    const b = ov && (ov.bots_detail || []).find((x) => x.bot_id === svg.dataset.bot);
    const s = state.botScale;
    if (!b || !s || !b.series.length) return;
    const r = svg.getBoundingClientRect();
    const t = s.t0 + ((ev.clientX - r.left) / r.width) * (s.t1 - s.t0);
    let p = b.series[0];
    for (const q of b.series) { if (q[0] <= t) p = q; else break; }
    const g = svg.querySelector(".bot-cursor");
    const vx = ((ev.clientX - r.left) / r.width) * 320;
    if (g) { g.setAttribute("visibility", "visible"); g.querySelector("line").setAttribute("x1", vx); g.querySelector("line").setAttribute("x2", vx); }
    tip.innerHTML = `<strong>${esc(b.bot_id)}</strong><br>${esc(sol(p[1], { signed: true }))} after ${num(p[2])} trade${p[2] === 1 ? "" : "s"}<br><span class="faint">${esc(clock(Math.min(t, Date.now())))}</span>`;
  } else {
    const item = ev.target.closest && ev.target.closest("[data-tip]");
    $$(".bot-cursor").forEach((g) => g.setAttribute("visibility", "hidden"));
    if (!item) { tip.hidden = true; return; }
    tip.textContent = item.dataset.tip;
  }
  tip.hidden = false;
  const x = Math.min(window.innerWidth - tip.offsetWidth - 12, ev.clientX + 14);
  const y = Math.min(window.innerHeight - tip.offsetHeight - 12, ev.clientY + 14);
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}

document.addEventListener("mousemove", (ev) => { if (state.view === "overview") botHover(ev); });
document.addEventListener("mouseleave", () => { const tip = $("#viz-tip"); if (tip) tip.hidden = true; }, true);

async function refreshOverview() {
  const [ov, tr, ar] = await Promise.all([call("overview"), call("trades", "all"), call("arena", true), refreshChat()]);
  if (ov.error) { $("#ov-updated").textContent = `Could not read the ledger: ${ov.error}`; return; }
  if (!ar.error) state.cache.competeLight = ar;
  state.cache.overview = ov;
  state.cache.recent = (tr.trades || []).slice(0, 8);
  renderOverview();
}

function renderOverview() {
  const ov = state.cache.overview;
  if (!ov) return;
  put($("#ov-compete"), competePanel(state.cache.competeLight, "overview"));
  renderBotDepth(ov);
  $$(".ranges button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.range === state.range)));
  if (state.hoverX == null) renderHeadline();
  drawChart();

  const budget = ov.credit_budget || 0;
  put($("#ov-stats"), [
    ["Closed trades", `${num(ov.closed_trades)}${ov.reverted ? `<small>${num(ov.reverted)} reverted</small>` : ""}`],
    ["Win rate", ov.win_rate == null ? DASH : pct(ov.win_rate * 100, { signed: false, digits: 0 })],
    ["Open now", num(ov.open_positions)],
    ["Average per trade", ov.closed_trades ? `<span class="${tone(ov.total_sol)}">${esc(sol(ov.total_sol / ov.closed_trades, { signed: true }))}</span>` : DASH],
    ["Credits today", ov.credits_today == null ? DASH : `${compact(ov.credits_today)}<small>of ${compact(budget)}</small>`],
  ].map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${v}</dd></div>`).join(""));

  const live = ov.live || {};
  const agoMin = (ms) => (ms ? (Date.now() - ms < 60_000 ? "just now" : `${dur((Date.now() - ms) / 1000)} ago`) : "never");
  $("#ov-live-meta").textContent = `${num(live.checks_hour || 0)} coin checks in the last hour · last signal ${agoMin(live.last_signal_ts)} · last entry ${agoMin(live.last_entry_ts)}`;
  const watching = live.watching || [];
  put($("#ov-live"), watching.length ? table("live", [
    { key: "symbol", label: "Coin", cls: "primary", render: (w) => `${esc(w.symbol)}<span class="sub">${esc(w.tier || "")}</span>` },
    { key: "progress", label: "Curve", render: (w) => `<span class="progress-cell">${bar((w.progress || 0) / 100, w.signal ? "pos" : "")}<span class="num">${isNum(w.progress) ? pct(w.progress, { signed: false, digits: 0 }) : DASH}</span></span>` },
    { key: "bot_id", label: "Closest bot", render: (w) => esc(w.bot_id || DASH) },
    { key: "passed", label: "Rules", render: (w) => (w.signal ? `<span class="pos">Signal</span>` : `<span class="gate-cell">${meter(w.passed, w.total)}<span>${w.passed}/${w.total}</span></span>`) },
    { key: "blocker", label: "What's in the way", cls: "reason", render: (w) => `<span title="${esc(w.blocker)}">${esc((w.blocker || "").replace(/^Blocked by /, ""))}</span>` },
  ], watching, { sortable: false, compact: true, rowAttrs: (w) => rowOpen("decision", w.id) })
    : emptyNote("No coin is near an entry window right now",
      `Coins show up here from 50% of their bonding curve, checked against all twenty bots every few seconds. ${num((live.tiers || {}).HOT || 0)} hot and ${num((live.tiers || {}).FOCUS || 0)} closely watched coins at the moment; when this stays empty for long, pump.fun is quiet.`));

  const recent = state.cache.recent || [];
  put($("#ov-trades"), recent.length
    ? table("recent", [
      { key: "time", label: "Time", render: (t) => esc(clock(t.closed || t.opened)) },
      { key: "symbol", label: "Coin", cls: "primary", render: (t) => esc(t.symbol) },
      { key: "bot_id", label: "Bot" },
      { key: "result", label: "Result", render: (t) => (t.closed ? `<span class="muted">${esc(t.exit_reason || STATUS_LABEL[t.status])}</span>` : tradeStatus(t)) },
      { key: "net_sol", label: "Net", num: true, render: (t) => (t.closed ? `<span class="${tone(t.net_sol)}">${esc(sol(t.net_sol, { signed: true }))}</span>` : `<span class="faint">${esc(sol(t.spend_sol))} in</span>`) },
    ], recent, { sortable: false, compact: true, rowAttrs: (t) => rowOpen("trade", t.position_id) })
    : emptyNote("No trades yet", "Every paper buy and sell is listed here with the reason it happened and what it cost."));

  put($("#ov-leaders"), (ov.leaders || []).length
    ? ov.leaders.map((b) => `<li data-open="bot" data-id="${esc(b.bot_id)}" tabindex="0">
        <div><div class="lead-name">${esc(b.bot_id)}</div><div class="lead-sub">${num(b.trades)} trade${b.trades === 1 ? "" : "s"} · ${esc(b.strategy)}</div></div>
        ${spark(b.series)}
        <span class="num ${tone(b.net_sol)}">${esc(sol(b.net_sol, { signed: true }))}</span></li>`).join("")
    : `<li class="empty">${ov.since_ms ? "No closed trades since you reset the total yet." : "No bots yet. The trainer seeds twenty on first start."}</li>`);

  const feed = (ov.activity || []).slice(0, 14);
  put($("#ov-feed"), feed.length
    ? feed.map((e) => {
      const open = e.position_id ? ` class="clickable" data-open="trade" data-id="${esc(e.position_id)}" tabindex="0"`
        : e.decision_id ? ` class="clickable" data-open="decision" data-id="${esc(e.decision_id)}" tabindex="0"` : "";
      const amount = isNum(e.sol) && e.kind !== "buy" ? `<span class="num ${tone(e.sol)}">${esc(sol(e.sol, { signed: true, unit: false }))}</span>` : "<span></span>";
      return `<li${open}><time>${esc(clock(e.ts))}</time><div><div class="feed-title${["alert", "revert", "cooloff", "skip"].includes(e.kind) ? " warn" : e.kind === "signal" ? " pos" : ""}">${esc(e.title)}</div>${e.detail ? `<div class="feed-detail">${esc(e.detail)}</div>` : ""}</div>${amount}</li>`;
    }).join("")
    : `<li class="empty">Buys, sells and alerts appear here as they happen.</li>`);

  $("#ov-updated").textContent = `Updated ${clock(Date.now(), { seconds: true })}`;
}

/* ------------------------------------------------------------------ thinking */

const KIND_LABEL = { check: "Checked", signal: "Signal", skip: "Skipped", enter: "Bought", exit: "Sold", lesson: "Lesson", model: "Model", cooloff: "Cooling off", action: "Action", training: "Training" };

function markdown(text) {
  const out = [];
  let list = false;
  let rows = null;
  const flushTable = () => {
    if (!rows) return;
    const body = rows.filter((r) => !/^\|?\s*-{2,}/.test(r.join("|").trim()));
    const [head, ...rest] = body;
    out.push(`<div class="table-wrap"><table class="compact"><thead><tr>${head.map((c) => `<th>${inline(c)}</th>`).join("")}</tr></thead><tbody>${rest.map((r) => `<tr>${r.map((c, i) => `<td${i ? ' class="num"' : ""}>${inline(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
    rows = null;
  };
  function inline(t) {
    return esc(t).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/\[\[([^\]|]+)(\|([^\]]+))?\]\]/g, (m, a, b, c) => c || a).replace(/(^|\s)_(.+?)_(?=\s|$)/g, "$1<em>$2</em>");
  }
  for (const raw of String(text || "").split(/\r?\n/)) {
    const line = raw.trim();
    if (line.startsWith("|")) { if (list) { out.push("</ul>"); list = false; } (rows = rows || []).push(line.replace(/^\||\|$/g, "").split("|").map((c) => c.trim())); continue; }
    flushTable();
    if (/^[-*] \[[ x!-]\] /.test(line)) {
      if (!list) { out.push("<ul>"); list = true; }
      const mark = line[3];
      out.push(`<li class="task ${mark === "x" ? "done" : mark === "!" ? "failed" : mark === "-" ? "skipped" : ""}">${inline(line.slice(6))}</li>`);
      continue;
    }
    if (/^[-*] /.test(line)) { if (!list) { out.push("<ul>"); list = true; } out.push(`<li>${inline(line.slice(2))}</li>`); continue; }
    if (list) { out.push("</ul>"); list = false; }
    if (/^#{1,4} /.test(line)) out.push(`<h4>${inline(line.replace(/^#+ /, ""))}</h4>`);
    else if (line) out.push(`<p>${inline(line)}</p>`);
  }
  flushTable();
  if (list) out.push("</ul>");
  return `<div class="md">${out.join("")}</div>`;
}

async function refreshThinking() {
  const r = await call("thinking", state.thinkFilter);
  if (r.error) { $("#thinking-meta").textContent = `Could not read decisions: ${r.error}`; return; }
  state.cache.thinking = r;
  renderThinking();
}

function renderThinking() {
  $$("[data-tfilter]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tfilter === state.thinkFilter)));
  const r = state.cache.thinking;
  if (!r) { put($("#thinking-closest"), LOADING); put($("#thinking-feed"), ""); return; }
  const c = r.counts || {};
  if (!state.exportNote) $("#thinking-meta").textContent = `Last hour: ${num(c.check || 0)} coin checks, ${num(c.signal || 0)} signals, ${num(c.skip || 0)} skips, ${num(c.enter || 0)} buys`;
  const running = state.status && state.status.running;
  put($("#thinking-closest"), (r.closest || []).length ? table("closest", [
    { key: "symbol", label: "Coin", cls: "primary", render: (e) => esc(e.symbol) },
    { key: "progress", label: "Curve", num: true, render: (e) => (isNum(e.progress) ? pct(e.progress, { signed: false }) : DASH) },
    { key: "title", label: "Closest bot", render: (e) => esc((e.title.split(": ")[1] || "").replace(/ passes .*/, "")) },
    { key: "closeness", label: "Rules passed", render: (e) => { const m = /passes (\d+) of (\d+)/.exec(e.title); return m ? `<span class="gate-cell">${meter(+m[1], +m[2])}<span>${m[1]} of ${m[2]}</span></span>` : (e.kind === "signal" ? `<span class="pos">All, signal sent</span>` : DASH); } },
    { key: "detail", label: "What's in the way", cls: "reason", render: (e) => `<span title="${esc(e.detail)}">${esc(e.detail || DASH)}</span>` },
  ], r.closest, { sortable: false, rowAttrs: (e) => rowOpen("decision", e.id) })
    : emptyNote(running ? "Nothing close yet" : "The bot is not running",
      running ? "Coins show up here once they pass 50% of their bonding curve. The bot hears every trade, so that takes seconds; checks repeat every 30 seconds while they stay interesting."
        : "Start it from the sidebar. Every coin that gets near a trade will be checked here against all twenty bots."));
  const events = r.events || [];
  put($("#thinking-feed"), events.length ? events.slice(0, 200).map((e) => {
    const target = e.position_id ? `data-open="trade" data-id="${esc(e.position_id)}"` : e.id.startsWith("d") ? `data-open="decision" data-id="${esc(e.id)}"` : "";
    const amount = isNum(e.sol) ? `<span class="num ${tone(e.sol)}">${esc(sol(e.sol, { signed: true, unit: false }))}</span>` : "<span></span>";
    return `<li class="${target ? "clickable" : ""}" ${target} tabindex="0"><div><time>${esc(clock(e.ts, { seconds: true }))}</time><div class="kind ${esc(e.kind)}">${esc(KIND_LABEL[e.kind] || e.kind)}</div></div>
      <div><div class="feed-title">${esc(e.title)}</div>${e.detail ? `<div class="feed-detail">${esc(e.detail)}</div>` : ""}</div>${amount}</li>`;
  }).join("") : `<li class="empty">${state.thinkFilter === "skip" ? "No skipped signals. A skip is logged when a bot wants in but a limit stops it (open positions, daily loss, size)." : "Decisions appear here as the bot makes them."}</li>`);
}

async function decisionDetail(id) {
  const d = await call("decision", id);
  if (d.error) return emptyNote("Could not load this decision", d.error);
  const e = d.event;
  $("#drawer-title").textContent = d.name ? `${e.symbol} · ${d.name}` : e.symbol || "Decision";
  const coin = d.coin || {};
  const facts = kv([
    ["Curve progress", isNum(coin.progress) ? pct(coin.progress, { signed: false }) : DASH],
    ["Market cap", isNum(coin.mcap) ? esc(sol(coin.mcap, { digits: 0 })) : DASH],
    ["Net buying, 30 s", isNum(coin.in30) ? esc(sol(coin.in30, { signed: true })) : DASH],
    ["Unique buyers, 60 s", isNum(coin.u60) ? num(coin.u60) : DASH],
    ["Trades seen", isNum(coin.trades) ? num(coin.trades) : DASH],
    ["Data tier", esc(coin.tier || DASH)],
  ]);
  if (e.kind === "skip") {
    return `<div class="why"><p>${esc(e.title)}</p><p class="faint">${esc(e.detail)}</p></div>
      <h3 class="section-title">Details</h3>${kv(Object.entries(d.skip || {}).filter(([k]) => !["kind", "key"].includes(k)).map(([k, v]) => [human(k), esc(plainValue(v))]))}${e.mint ? linkRow(e.mint) : ""}`;
  }
  const checklist = (d.checklist || []).length
    ? `<ul class="checks">${d.checklist.map((c) => `<li class="${c.ok ? "ok" : "no"}">${c.ok ? icon("check") : icon("dash")}<span>${esc(c.label)}</span><span><span class="val">${esc(c.value)}</span>${c.need.toLowerCase() === c.label.toLowerCase() ? "" : `<span class="tgt">needs ${esc(c.need)}</span>`}</span></li>`).join("")}</ul>`
    : emptyNote("No checklist", "This record has no per-rule detail.");
  const verdicts = table("verdicts", [
    { key: "bot_id", label: "Bot", cls: "primary", render: (v) => `${esc(v.bot_id)}<span class="sub">${esc(v.strategy)}</span>` },
    { key: "passed", label: "Rules", render: (v) => `<span class="gate-cell">${meter(v.passed, v.total)}<span>${v.passed}/${v.total}</span></span>` },
    { key: "label", label: "Blocked by", cls: "reason short", render: (v) => (v.ok ? `<span class="pos">Nothing, wants in</span>` : `<span title="${esc(`${v.label}: ${v.value}, needs ${v.need}`)}">${esc(v.label)}: ${esc(v.value)}</span>`) },
  ], d.verdicts || [], { sortable: false, compact: true });
  const okCount = (d.checklist || []).filter((c) => c.ok).length;
  return `<div class="big-line">${esc(e.kind === "signal" ? "Buy signal" : `${okCount} of ${(d.checklist || []).length} rules pass`)}</div>
    <p class="muted" style="margin-top:4px">${esc(clock(e.ts, { seconds: true }))} · ${esc(e.detail || "")}</p>
    <h3 class="section-title">The coin at that moment</h3>${facts}
    <h3 class="section-title">Closest bot: ${esc(d.best_bot || "")}</h3>${checklist}
    <h3 class="section-title">Every bot's verdict</h3>${verdicts}
    ${e.mint ? linkRow(e.mint) : ""}`;
}

async function exportThinking() {
  const btn = $("#export-thinking");
  btn.disabled = true;
  const r = await call("export_thinking", 2);
  btn.disabled = false;
  state.exportNote = true;
  $("#thinking-meta").textContent = r.error ? `Export failed: ${r.error}` : `Saved ${r.path.split(/[\\/]/).slice(-2).join("/")}. The folder is open; drag the file into a chat.`;
  setTimeout(() => { state.exportNote = false; }, 15000);
}

/* ------------------------------------------------------------------ wallet */

async function refreshWallet() {
  const r = await call("wallet");
  if (r.error) { $("#wallet-meta").textContent = `Could not read the wallet: ${r.error}`; return; }
  state.cache.wallet = r;
  renderWallet();
}

function renderWallet() {
  const w = state.cache.wallet;
  if (!w) return put($("#wallet-body"), LOADING);
  const rules = w.rules || {};
  $("#wallet-meta").textContent = `Shared by every bot · round ${num(w.epoch || 1)} started at ${num(w.start_sol, 2)} SOL${w.wallet_training ? " · training now" : ""}`;
  const exposure = Math.max(0, w.exposure_pct || 0);
  const positions = (w.positions || []).length ? table("wallet-pos", [
    { key: "symbol", label: "Coin", cls: "primary", render: (p) => `${esc(p.symbol)}<span class="sub">${esc(p.bot_id)}${p.migrated ? " · on PumpSwap" : ""}</span>` },
    { key: "cost_sol", label: "Size", num: true, render: (p) => esc(sol(p.cost_sol, { unit: false })) },
    { key: "value_sol", label: "Worth now", num: true, render: (p) => esc(sol(p.value_sol, { unit: false })) },
    { key: "pnl_sol", label: "Profit", num: true, render: (p) => `<span class="${tone(p.pnl_sol)}">${esc(sol(p.pnl_sol, { signed: true, unit: false }))}<span class="sub">${esc(pct(p.pnl_pct))}</span></span>` },
    { key: "stop_sol", label: "Stop loss", num: true, render: (p) => (p.stop_sol == null ? DASH : `${esc(sol(p.stop_sol, { unit: false }))}<span class="sub">-${num(p.stop_pct, 0)}%</span>`) },
    { key: "trail_sol", label: "Trailing stop", num: true, render: (p) => (p.trail_sol == null ? DASH : `${esc(sol(p.trail_sol, { unit: false }))}<span class="sub">${num(p.trail_pct, 0)}% off the high</span>`) },
    { key: "take", label: "Take profit", cls: "reason", render: (p) => esc(p.take || DASH) },
    { key: "held_s", label: "Held", num: true, render: (p) => esc(dur(p.held_s)) },
  ], w.positions, { rowAttrs: (p) => rowOpen("trade", p.id) }) : emptyNote("No open trades", "Every bot buys from this one wallet. Open positions, what they are worth and where they will be sold show up here.");
  put($("#wallet-body"), `
    <div class="headline-value">${esc(sol(w.equity_sol, { unit: false }))}<span class="unit">SOL</span></div>
    <p class="headline-caption">Paper wallet balance: ${esc(num(w.start_sol, 2))} SOL start plus every closed trade, after all fees</p>
    <dl class="stats" style="margin-top:18px">
      <div><dt>In open trades</dt><dd>${esc(sol(w.committed_sol, { unit: false }))}<small>SOL</small></dd></div>
      <div><dt>Free to trade</dt><dd>${esc(sol(w.available_sol, { unit: false }))}<small>SOL</small></dd></div>
      <div><dt>Deploy cap</dt><dd>${esc(sol(w.cap_sol, { unit: false }))}<small>${num(rules.pool_cap_pct, 0)}% of wallet</small></dd></div>
      <div><dt>Open profit</dt><dd class="${tone(w.unrealized_sol)}">${esc(sol(w.unrealized_sol, { signed: true, unit: false }))}<small>SOL</small></dd></div>
      <div><dt>Deployed</dt><dd>${pct(exposure, { signed: false, digits: 0 })}</dd></div>
    </dl>
    <div style="margin-top:14px">${bar(exposure / Math.max(1, rules.pool_cap_pct || 70), exposure > (rules.pool_cap_pct || 70) * 0.9 ? "warn" : "pos")}</div>
    <h2 class="section-title">Open trades</h2>${positions}
    <h2 class="section-title">Bot shares in use</h2>
    <div class="note-row"><p class="muted">Each bot may lose up to its ${num(w.portion_sol, 2)} SOL share. When the share is used up, that bot pauses, trains, and gets a fresh share. Below ${num(w.reset_below_pct, 0)}% of the start, the whole wallet trains and starts a new round.</p>
      <button class="btn small" data-confirm="reset_wallet" data-confirm-label="Click again: train, then reset">Reset paper wallet</button></div>
    ${(w.portions || []).length ? table("wallet-shares", [
      { key: "bot_id", label: "Bot", cls: "primary" },
      { key: "balance_sol", label: "Share left", render: (x) => { const f = x.size_sol ? Math.max(0, Math.min(1, x.balance_sol / x.size_sol)) : 0; return `<span class="progress-cell">${bar(f, f < 0.4 ? "neg" : f < 0.7 ? "warn" : "pos")}<span class="num">${esc(sol(x.balance_sol, { unit: false }))}</span></span>`; } },
      { key: "committed_sol", label: "In trades", num: true, render: (x) => esc(sol(x.committed_sol, { unit: false })) },
      { key: "training", label: "State", render: (x) => (x.training ? `<span class="badge wait">Training</span>` : x.benched ? `<span class="badge bad">Sitting out</span>` : `<span class="badge ok">Trading</span>`) },
    ], w.portions, { compact: true, rowAttrs: (x) => rowOpen("bot", x.bot_id) }) : emptyNote("Every share is untouched", "Shares that have been used show here.")}
    <div class="cols" style="margin-top:8px">
      <div><h2 class="section-title">Rules that keep any bot from getting greedy</h2>${kv([
        ["Trade size", `${num(rules.min_trade, 2)}-${num(rules.max_trade, 2)} SOL`],
        ["Most of the wallet in open trades", `${num(rules.pool_cap_pct, 0)}%`],
        ["Each bot's share", `${num(rules.portion_sol, 2)} SOL, then it trains`],
        ["Bots in one coin", `at most ${num(rules.max_bots_per_coin)}`],
        ["Open trades per bot", num(rules.max_open_per_bot)],
        ["Daily loss limit per bot", `${num(rules.daily_loss_sol, 2)} SOL`],
        ["Losing streak", "3 losses in a row: the bot cools off 30 min"],
      ])}</div>
      <div><h2 class="section-title">Money in open trades, by bot</h2>${(w.per_bot || []).length ? kv(w.per_bot.map(([b, v]) => [b, `${esc(sol(v))}`])) : emptyNote("Nothing deployed", "Each bot's share of the wallet shows here while it holds trades.")}</div>
    </div>`);
}

/* ------------------------------------------------------------------ terminal */

state.term = { lines: [], filter: "all", stick: true };

async function refreshTerminal() {
  const r = await call("terminal", false);
  if (r.error || !r.lines) return;
  const t = state.term;
  t.lines.push(...r.lines);
  if (t.lines.length > 2000) t.lines.splice(0, t.lines.length - 2000);
  appendTerminal(r.lines);
  $("#terminal-meta").textContent = `${num(t.lines.length)} lines · ${t.stick ? "following live" : "paused: scroll to the bottom to follow"}`;
}

function termLine(l) {
  const d = new Date(l.t);
  const time = `${d.toLocaleTimeString("en-GB")}.${String(d.getMilliseconds()).padStart(3, "0")}`;
  const cls = l.level === "ERROR" || l.level === "CRITICAL" ? "error" : l.cat;
  return `<div class="tl ${esc(cls)}"><time>${esc(time)}</time><span class="src">${esc(l.src)}</span><span class="txt">${esc(l.text)}</span></div>`;
}

function appendTerminal(lines) {
  const el = $("#term");
  const t = state.term;
  const keep = lines.filter((l) => t.filter === "all" || l.cat === t.filter || (t.filter === "problem" && l.level !== "INFO"));
  if (!keep.length) return;
  el.insertAdjacentHTML("beforeend", keep.map(termLine).join(""));
  while (el.childElementCount > 1500) el.removeChild(el.firstChild);
  if (t.stick) el.scrollTop = el.scrollHeight;
}

function renderTerminal() {
  const el = $("#term");
  const t = state.term;
  $$("[data-term]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.term === t.filter)));
  el.innerHTML = "";
  appendTerminal(t.lines);
}

/* ------------------------------------------------------------------ bot chatter (overview) */

state.chat = { lines: [], stick: true, started: false };
const CHAT_MAX = 400;

async function refreshChat() {
  const r = await call("chatter", !state.chat.started);
  state.chat.started = true;
  if (r.error || !r.lines) return;
  const seen = new Set(state.chat.lines.map((l) => l.id));
  const fresh = r.lines.filter((l) => !seen.has(l.id));
  if (!fresh.length && state.chat.lines.length) return;
  state.chat.lines.push(...fresh);
  state.chat.lines.sort((a, b) => a.t - b.t);
  if (state.chat.lines.length > CHAT_MAX) state.chat.lines.splice(0, state.chat.lines.length - CHAT_MAX);
  renderChat(fresh);
}

function chatLine(l) {
  const d = new Date(l.t);
  const who = /^Bot_\d+/.test(l.who) ? l.who.replace("Bot_", "Bot ") : l.who;
  return `<div class="cl ${esc(l.tone)}"><time>${esc(d.toLocaleTimeString("en-GB"))}</time><span class="who">(${esc(who)})</span><span class="txt">${esc(l.text)}</span></div>`;
}

function renderChat(fresh) {
  const el = $("#ov-chat");
  if (!el) return;
  const c = state.chat;
  if (!el.childElementCount || !fresh) el.innerHTML = c.lines.length ? c.lines.map(chatLine).join("")
    : `<div class="cl system"><span class="txt">The bots talk here: every coin they check, buy and sell, every lesson and training session.</span></div>`;
  else el.insertAdjacentHTML("beforeend", fresh.map(chatLine).join(""));
  while (el.childElementCount > CHAT_MAX) el.removeChild(el.firstChild);
  if (c.stick) el.scrollTop = el.scrollHeight;
  const meta = $("#ov-chat-meta");
  if (meta) meta.textContent = c.stick ? "following live" : "paused: scroll to the bottom to follow";
}

function bindChat() {
  const el = $("#ov-chat");
  if (!el) return;
  el.addEventListener("scroll", () => {
    state.chat.stick = el.scrollHeight - el.scrollTop - el.clientHeight < 30;
    const meta = $("#ov-chat-meta");
    if (meta) meta.textContent = state.chat.stick ? "following live" : "paused: scroll to the bottom to follow";
  });
}

/* ------------------------------------------------------------------ training */

const STEP_MARK = { done: "check", skipped: "dash", failed: "close", running: "training", pending: "dash" };

async function refreshTraining() {
  const r = await call("training");
  if (r.error) { $("#training-meta").textContent = `Could not read training: ${r.error}`; return; }
  state.cache.training = r;
  renderTraining();
}

function stepList(steps) {
  return `<ol class="steps">${(steps || []).map((s) => {
    const took = s.finished && s.started ? `${dur(Math.max(0, s.finished - s.started))}` : s.status === "running" && s.started ? `${dur(Math.max(0, Date.now() / 1000 - s.started))}` : "";
    return `<li class="${esc(s.status)}"><span class="mark">${icon(STEP_MARK[s.status] || "dash")}</span><div><div class="step-title">${esc(s.title)}${took ? `<span class="faint"> · ${esc(took)}</span>` : ""}</div>${s.detail ? `<div class="step-detail">${esc(s.detail)}</div>` : ""}</div></li>`;
  }).join("")}</ol>`;
}

function renderTraining() {
  const r = state.cache.training;
  if (!r) return put($("#training-body"), LOADING);
  const active = r.active;
  const queue = r.queue || [];
  const settings = r.settings || {};
  const pool = r.pool || {};
  const next = r.next_routine_ts ? Math.max(0, r.next_routine_ts - Date.now() / 1000) : null;
  $("#training-meta").textContent = active ? `Training now: ${active.label}` : queue.length ? `${queue.length} session${queue.length === 1 ? "" : "s"} waiting`
    : !r.running ? "The bot is not running" : next != null ? `Next hourly training in ${dur(next)}` : "Idle";

  const nowBlock = active ? `<div class="train-now">
      <div class="big-line">${esc(active.label)}</div>
      <p class="muted" style="margin:4px 0 14px">${esc(active.reason)} · started ${esc(clock(active.started * 1000, { seconds: true }))}</p>
      ${stepList(active.steps)}</div>`
    : emptyNote(r.running ? "No training session running" : "The bot is not running",
      r.running ? `Bots train when they use up their ${num(settings.portion_sol, 2)} SOL share, after a single loss of 35% or more, every hour, and when the whole wallet falls below ${num(settings.reset_below_pct, 0)}% of its start.`
        : "Start it from the sidebar. Training sessions run inside the bot.");

  const queueBlock = queue.length ? `<h2 class="section-title">Waiting</h2>${kv(queue.map((q) => [q.label, esc(q.reason)]))}` : "";

  const bots = (r.bots || []).filter((b) => b.known);
  const botTable = bots.length ? table("training-bots", [
    { key: "bot_id", label: "Bot", cls: "primary", render: (b) => `${esc(b.bot_id)}<span class="sub">${esc(b.strategy)}</span>` },
    { key: "balance_sol", label: "Share left", render: (b) => {
      const f = b.size_sol ? Math.max(0, Math.min(1, b.balance_sol / b.size_sol)) : 0;
      return `<span class="progress-cell">${bar(f, f < 0.4 ? "neg" : f < 0.7 ? "warn" : "pos")}<span class="num">${esc(sol(b.balance_sol, { unit: false }))} of ${esc(sol(b.size_sol, { unit: false }))}</span></span>`;
    } },
    { key: "committed_sol", label: "In trades", num: true, render: (b) => (b.committed_sol ? esc(sol(b.committed_sol, { unit: false })) : DASH) },
    { key: "trainings", label: "Trainings", num: true, render: (b) => num(b.trainings) },
    { key: "training", label: "State", render: (b) => (!b.built ? `<span class="badge off" title="This strategy cannot trade yet">Not built</span>`
      : b.training ? `<span class="badge wait">Training</span>`
      : b.benched ? `<span class="badge bad" title="${esc(b.benched)}">Sitting out</span>` : `<span class="badge ok">Trading</span>`) },
  ], bots, { rowAttrs: (b) => rowOpen("bot", b.bot_id) }) : emptyNote("No shares yet", "Each bot's share of the paper wallet shows here once the engine is running.");

  const changes = (r.changes || []).length ? `<ol class="changes">${r.changes.map((c) => `<li><div><time>${esc(clock(c.ts))}</time> <strong>${esc(c.bot_id)}</strong> <span class="muted">${esc(c.verdict)}</span></div>
      ${(c.changes || []).length ? `<ul>${c.changes.slice(0, 6).map((x) => `<li>${esc(x)}</li>`).join("")}${c.changes.length > 6 ? `<li class="faint">and ${c.changes.length - 6} more</li>` : ""}</ul>` : ""}</li>`).join("")}</ol>`
    : emptyNote("No rule changes yet", "When a training session finds rules that also win on coins it never saw, the change and its evidence are listed here.");

  const history = (r.history || []).length ? table("training-history", [
    { key: "started", label: "When", render: (h) => esc(clock(h.started * 1000)) },
    { key: "label", label: "Session", cls: "primary", render: (h) => esc(h.label) },
    { key: "took", label: "Took", num: true, render: (h) => esc(h.finished && h.started ? dur(h.finished - h.started) : DASH) },
    { key: "summary", label: "Outcome", cls: "reason", render: (h) => `<span title="${esc(h.summary)}">${esc(h.summary || h.status)}</span>` },
  ], r.history, { sortable: false, rowAttrs: (h) => rowOpen("training", h.id) })
    : emptyNote("No sessions yet", "Finished sessions are listed here. Open one for the full report: what the bot did, why it lost and what it changed.");

  const ins = r.insights;
  const localHour = (h) => { const d = new Date(); d.setUTCHours(h, 0, 0, 0); return d.getHours(); };
  const learned = !ins ? emptyNote("Nothing learned yet", "The first training session replays every recorded coin and fills this in.") : `
    <p class="muted" style="margin-bottom:10px">From replaying ${num(ins.coins)} recorded coins over ${num(ins.days, 1)} days: ${esc(ins.policy)}. Updated ${esc(clock(ins.ts * 1000))}.</p>
    <div class="cols">
      <div><h3 class="section-title">Where on the curve to buy</h3>${table("ins-level", [
        { key: "level", label: "Bought at", render: (x) => `${num(x.level)}%` },
        { key: "coins", label: "Coins", num: true, render: (x) => num(x.coins) },
        { key: "graduated_pct", label: "Graduated", num: true, render: (x) => `${num(x.graduated_pct, 0)}%` },
        { key: "dump_pct", label: "Dumped", num: true, render: (x) => `<span class="${x.dump_pct >= 10 ? "neg" : ""}">${num(x.dump_pct, 0)}%</span>` },
        { key: "mean_pct", label: "Average", num: true, render: (x) => `<span class="${tone(x.mean_pct)}">${esc(pct(x.mean_pct))}</span>` },
        { key: "mean_without_dumps_pct", label: "Without dumps", num: true, render: (x) => (x.mean_without_dumps_pct == null ? DASH : `<span class="${tone(x.mean_without_dumps_pct)}">${esc(pct(x.mean_without_dumps_pct))}</span>`) },
      ], ins.by_level || [], { sortable: false, compact: true })}</div>
      <div><h3 class="section-title">Best and worst hours (your time, 10+ coins)</h3>${table("ins-hour", [
        { key: "utc_hour", label: "Hour", render: (x) => `${String(localHour(x.utc_hour)).padStart(2, "0")}:00` },
        { key: "coins", label: "Coins", num: true, render: (x) => num(x.coins) },
        { key: "graduated_pct", label: "Graduated", num: true, render: (x) => `${num(x.graduated_pct, 0)}%` },
        { key: "mean_pct", label: "Average", num: true, render: (x) => `<span class="${tone(x.mean_pct)}">${esc(pct(x.mean_pct))}</span>` },
      ], [...(ins.by_hour || [])].filter((x) => x.coins >= 10).sort((a, b) => b.mean_pct - a.mean_pct).filter((x, i, arr) => i < 4 || i >= arr.length - 4), { sortable: false, compact: true })}
      ${ins.dump_model ? `<p class="muted" style="margin-top:10px">${esc(ins.dump_model.summary)}.</p>` : ""}</div>
    </div>`;
  put($("#training-body"), `
    <dl class="stats">
      <div><dt>Paper wallet</dt><dd>${esc(sol(pool.equity_sol, { unit: false }))}<small>of ${esc(sol(pool.start_sol || settings.pool_sol, { unit: false }))} SOL</small></dd></div>
      <div><dt>Wallet round</dt><dd>${num(pool.epoch || (r.wallet || {}).epoch || 1)}</dd></div>
      <div><dt>Share per bot</dt><dd>${num(settings.portion_sol, 2)}<small>SOL</small></dd></div>
      <div><dt>Wallet resets below</dt><dd>${num(settings.reset_below_pct, 0)}%</dd></div>
      <div><dt>Sessions so far</dt><dd>${num((r.history || []).length)}</dd></div>
    </dl>
    <h2 class="section-title" style="margin-top:26px">What the replay has learned</h2>${learned}
    <div class="cols" style="margin-top:30px">
      <div><h2 class="section-title">Now</h2>${nowBlock}${queueBlock}
        <h2 class="section-title" style="margin-top:30px">Past sessions</h2>${history}
        <h2 class="section-title" style="margin-top:30px">Rule changes from training</h2>${changes}</div>
      <div><h2 class="section-title">Each bot's share of the wallet</h2>${botTable}</div>
    </div>`);
}

async function trainingDetail(id) {
  const r = await call("training_session", id);
  if (r.error) return emptyNote("Could not load this session", r.error);
  const s = r.session || {};
  $("#drawer-title").textContent = s.label || "Training";
  return `<p class="muted">${esc(s.reason || "")}</p>
    <h3 class="section-title">Steps</h3>${stepList(s.steps)}
    ${r.report_text ? `<h3 class="section-title">Full report</h3>${markdown(r.report_text.replace(/^# .*\n/, ""))}` : ""}
    ${s.report ? `<p class="faint" style="margin-top:14px">Saved as ${esc(s.report)}. <button class="btn small" data-folder="memory">Open the memory folder</button></p>` : ""}`;
}

/* ------------------------------------------------------------------ team */

async function refreshTeam() {
  const r = await call("team");
  if (r.error) { $("#team-meta").textContent = `Could not read the team: ${r.error}`; return; }
  state.cache.team = r;
  renderTeam();
}

const AGENT_NAME = (a) => a.replace(/^councilor_/, "").replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());

function accuracyCell(x) {
  if (!x.judged) return `<span class="faint">no votes judged yet</span>`;
  return `<span class="${x.accuracy >= 0.6 ? "pos" : x.accuracy < 0.45 ? "neg" : ""}">${num(100 * x.accuracy, 0)}%</span><span class="sub">of ${num(x.judged)}</span>`;
}

function renderTeam() {
  const r = state.cache.team;
  if (!r) return put($("#team-body"), LOADING);
  const base = r.base || {};
  $("#team-meta").textContent = base.labelled ? `${num(base.labelled)} reads judged · ${num(100 * (base.good_rate || 0), 0)}% of those coins were good trades` : "Reads are judged about an hour after each signal";
  const snipers = (r.snipers || []).map((g) => `<div class="team-card"><h3>${esc(g.style)}</h3><p class="faint">${num(g.bots.length)} bots</p>${table(`team-${g.style}`, [
    { key: "bot_id", label: "Bot", cls: "primary" },
    { key: "trades", label: "Trades this round", num: true, render: (b) => `${num(b.trades)}<span class="sub">${num(b.won)} won</span>` },
    { key: "net_sol", label: "Net", num: true, render: (b) => `<span class="${tone(b.net_sol)}">${esc(sol(b.net_sol, { signed: true, unit: false }))}</span>` },
  ], g.bots, { sortable: false, compact: true, rowAttrs: (b) => rowOpen("bot", b.bot_id) })}</div>`).join("");
  const specialists = (r.specialists || []).map((j) => `<div class="team-card"><h3>${esc(j.title)}</h3><p class="faint">${esc(j.question)}</p>${table(`team-${j.job}`, [
    { key: "agent", label: "Bot", cls: "primary", render: (a) => `${esc(AGENT_NAME(a.agent))}<span class="sub">${esc(a.info)}</span>` },
    { key: "accuracy", label: "Right", num: true, render: accuracyCell },
    { key: "approve", label: "Said buy", num: true, render: (a) => num(a.approve) },
    { key: "veto", label: "Said avoid", num: true, render: (a) => num(a.veto) },
  ], j.agents, { sortable: false, compact: true })}</div>`).join("");
  const councilors = "" && table("team-councilors", [
    { key: "name", label: "Councilor", cls: "primary", render: (c) => `${esc(c.name === "none" ? "No council" : AGENT_NAME(c.name))}<span class="sub">${esc(c.info)}</span>` },
    { key: "accuracy", label: "Right", num: true, render: (c) => (c.name === "none" ? `<span class="faint">control group</span>` : accuracyCell(c)) },
    { key: "veto", label: "Vetoes", num: true, render: (c) => (c.name === "none" ? DASH : num(c.veto)) },
    { key: "bots", label: "Snipers", cls: "reason", render: (c) => esc((c.bots || []).join(", ") || DASH) },
  ], r.councilors || [], { sortable: false, compact: true });
  const recent = (r.recent || []).length ? `<div>${r.recent.map((v) => {
    const vetoes = v.veto.map(([a, why]) => `${AGENT_NAME(a)}: ${why}`).join("; ");
    const dec = Object.entries(v.decisions || {}).map(([k, ok]) => `${k} ${ok ? "yes" : "no"}`).join(", ");
    return `<div class="log-line"><time>${esc(clock(v.ts))}</time><span><strong>${esc(v.symbol)}</strong>${isNum(v.progress) ? ` at ${num(v.progress, 0)}%` : ""}: ${num(v.approve.length)} said buy, ${num(v.veto.length)} said avoid${vetoes ? ` (${esc(vetoes)})` : ""}${v.outcome ? ` · turned out <span class="${v.outcome === "good" ? "pos" : v.outcome === "bad" ? "neg" : "faint"}">${esc(v.outcome)}</span>` : ""}</span></div>`;
  }).join("")}</div>` : emptyNote("No council votes yet", "Votes appear the moment a sniper wants a coin.");
  const other = kv((r.other || []).map((o) => [o.job, `<span title="${esc(o.what)}">${esc(o.status)}</span><span class="sub" style="display:block;text-align:right">${esc(o.what)}</span>`]));
  put($("#team-body"), `
    <h2 class="section-title">Snipers: find and take entries</h2><div class="team-grid">${snipers}</div>
    <h2 class="section-title" style="margin-top:30px">Specialists: their read on every coin a sniper takes (never a vote)</h2><div class="team-grid">${specialists}</div>
    <h3 class="section-title" style="margin-top:22px">Latest reads</h3>${recent}
    <h2 class="section-title" style="margin-top:30px">Support crew: jobs that serve every trader${r.in_match ? " (most pause during a match)" : ""}</h2>${other}
    <h2 class="section-title" style="margin-top:30px">Shared memory: what every trader reads</h2>${sharedMemory(r.shared || {})}`);
}

function knowledgeBlock(k) {
  if (!k || !k.playbook) return `<p class="faint">The librarian builds the team's knowledge a few minutes after the bot starts, then every hour.</p>`;
  const list = (items) => `<ul class="methods">${(items || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>`;
  const pb = k.playbook;
  const bands = (k.bands || []).filter((b) => b.n).map((b) => `<tr><td>${esc(b.band)}</td><td class="num">${num(b.n)}</td><td class="num">${num(b.graduated_pct || 0)}%</td><td class="num">${num(b.dumped_pct, 0)}%</td><td class="num"><span class="${tone(b.avg)}">${b.avg > 0 ? "+" : ""}${num(b.avg, 1)}%</span></td><td class="num">${b.median > 0 ? "+" : ""}${num(b.median, 1)}%</td></tr>`).join("");
  const coins = (k.best_coins || []).map((c) => `<li><strong>${esc(c.symbol)}</strong> <span class="faint">${esc(c.mint.slice(0, 6))}</span>: bought at ${num(c.entry_pct, 1)}%, <span class="pos">+${num(c.roi, 0)}%</span>${c.graduated ? ", graduated" : ""} <span class="faint">(buy/sell ${num(c.bs30, 2)}, ${num(c.u60)} buyers a minute, watched ${num(c.watched_min, 1)} min)</span></li>`).join("");
  const devs = (k.worst_devs || []).map((w) => `<li><span class="mono">${esc(w.creator.slice(0, 10))}…</span> <span class="faint">${num(w.dumped_or_rugged)} of ${num(w.seen)} coins dumped or rugged, ${num(w.launches)} launches, ${num(w.graduated)} graduated</span></li>`).join("");
  const traders = (k.best_traders || []).map((t) => `<li><span class="mono">${esc(t.wallet.slice(0, 10))}…</span> <span class="faint">followers won ${num(t.follower_win_pct, 0)}%, averaged ${t.follower_avg_pct > 0 ? "+" : ""}${num(t.follower_avg_pct, 1)}% over ${num(t.trades)} trades, holds ${dur(t.median_hold_s)}</span></li>`).join("");
  const research = (k.research || []).map((r) => `<li><span class="badge ${r.status === "held" ? "ok" : r.status === "rejected" ? "bad" : "wait"}">${esc(r.status)}</span> ${esc(r.text)}</li>`).join("");
  return `<p class="faint">Rebuilt ${esc(clock((k.built_ts || 0) * 1000))} from ${num(k.coins)} recorded coins (${num(k.days, 1)} days) and the bots' own trades. Every competitor reads a digest of this before each decision; the full text is in memory/Shared memory.md.</p>
    <div class="cols"><div><h3 class="section-title">When to ape in</h3>${list(pb.ape_in)}<h3 class="section-title">When to get out</h3>${list(pb.get_out)}</div>
    <div><h3 class="section-title">When to hold</h3>${list(pb.hold)}<h3 class="section-title">When to sell fast</h3>${list(pb.sell_fast)}</div></div>
    <h3 class="section-title">The math: buying at each curve level</h3><div class="table-wrap"><table class="periods"><thead><tr><th>Bought at</th><th class="num">Coins</th><th class="num">Graduated</th><th class="num">Dumped</th><th class="num">Average</th><th class="num">Median</th></tr></thead><tbody>${bands}</tbody></table></div>
    <div class="cols"><div><h3 class="section-title">Best coins of the last 24 hours</h3>${coins ? `<ul class="methods">${coins}</ul>` : `<p class="faint">None yet.</p>`}
      <h3 class="section-title">Best traders (tracked wallets)</h3>${traders ? `<ul class="methods">${traders}</ul>` : `<p class="faint">None yet.</p>`}</div>
    <div><h3 class="section-title">Worst devs (${num(k.worst_devs_total || 0)})</h3>${devs ? `<ul class="methods">${devs}</ul>` : `<p class="faint">None found.</p>`}
      <h3 class="section-title">Research, checked on our coins</h3><ul class="methods">${research}</ul></div></div>`;
}

function sharedMemory(s) {
  const list = (items, empty) => (items && items.length ? `<ul class="methods">${items.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : `<p class="faint">${esc(empty)}</p>`);
  return `<div class="cols"><div>${kv([["Market right now", esc(s.market || "no reading")], ["Smart wallets watched", s.wallets == null ? DASH : num(s.wallets)]])}
    <h3 class="section-title">Research lessons (tried in every training session)</h3>${list(s.lessons, "none")}</div>
    <div><h3 class="section-title" style="margin-top:0">Methods proven in matches</h3>${list(s.methods, "Nothing proven yet: a method lands here only after it made money over several trades in a match.")}
    <h3 class="section-title">Champions</h3>${list(s.champions, "No match finished yet.")}</div></div>
    <h2 class="section-title" style="margin-top:30px">What the team knows</h2>${knowledgeBlock(s.knowledge)}`;
}

/* ------------------------------------------------------------------ bots */

function botStateBadge(b) {
  const cls = b.state === "trading" ? "ok" : b.state === "watching" ? "" : b.state === "waiting" ? "wait" : "off";
  const short = b.state === "trading" ? "Trading" : b.state === "watching" ? "Watching" : b.state === "waiting" ? "Waiting for wallets" : "Not built yet";
  const rec = b.record && b.record.trades ? ` Live record (${num(b.record.hours || 72)} h): ${sol(b.record.net_sol, { signed: true })} over ${num(b.record.trades)} trades.` : "";
  const stake = b.tier === "star" ? `<span class="sub pos" title="${esc(`Money follows results: a bigger share of the wallet (${num(b.stake_sol, 2)} SOL).${rec}`)}">Star · stake ${num(b.stake_sol, 2)} SOL</span>`
    : b.tier === "weak" ? `<span class="sub" title="${esc(`Money follows results: a smaller share of the wallet (${num(b.stake_sol, 2)} SOL).${rec}`)}">Reduced stake ${num(b.stake_sol, 2)} SOL</span>`
    : b.tier === "drainer" ? `<span class="sub neg" title="${esc(`${b.benched}${rec}`)}">Sits out: drained the wallet</span>` : "";
  const proof = b.small_bets ? `<span class="sub" title="${esc(`Prove it first: a fifth of the normal bet until luck is ruled out. Picture gamblers who bet a fixed part of their money on every trade of this bot. Without an edge they turn 1 into ${num(b.proof_needs)} at most once in ${num(b.proof_needs)} times, however long one waits. After ${num(b.proof_trades)} trades their 1 is now ${num(b.proof_money, 2)}.`)}">Small bets · proof ${pct(Math.max(0, Math.min(100, (100 * Math.log(b.proof_money)) / Math.log(b.proof_needs))), { signed: false, digits: 0 })}</span>` : "";
  return `<span class="badge ${cls}" title="${esc(b.state_label)}">${esc(short)}</span>${stake}${proof}`;
}

function gateCell(g) {
  if (!g.selected) return `<span class="faint">Still tuning</span>`;
  if (g.eligible) return `<span class="gate-cell">${meter(g.total, g.total)}<span class="pos">Passed</span></span>`;
  return `<span class="gate-cell">${meter(g.met, g.total)}<span>${g.met} of ${g.total}</span></span>`;
}

async function refreshBots() {
  const [r, ar] = await Promise.all([call("bots"), call("arena", true)]);
  if (r.error) { $("#bots-meta").textContent = `Could not read bots: ${r.error}`; return; }
  if (!ar.error) state.cache.competeLight = ar;
  state.cache.bots = r.bots;
  renderBots();
}

function evolveTimeLocal() {
  const hour = (state.status && state.status.evolve_hour_utc) ?? 7;
  const d = new Date();
  d.setUTCHours(hour, 0, 0, 0);
  return d.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" });
}

function renderBots() {
  if (!state.competeDirty) put($("#bots-compete"), competePanel(state.cache.competeLight, "bots"));  // never reset the form while you edit it
  if (state.cache.bots == null) return put($("#bots-table"), LOADING);
  const bots = state.cache.bots;
  const gen = Math.max(1, ...bots.map((b) => b.generation || 1));
  $("#bots-meta").textContent = `${bots.length} alive · generation ${gen} · evolves daily at ${evolveTimeLocal()}`;
  put($("#bots-table"), bots.length ? table("bots", [
    { key: "rank", label: "#", render: (b) => `<span class="faint">${b.rank}</span>` },
    { key: "bot_id", label: "Bot", cls: "primary", render: (b) => `${esc(b.bot_id)}<span class="sub">${esc(b.strategy)} · gen ${b.generation}</span>` },
    { key: "state", label: "Status", render: botStateBadge },
    { key: "trades", label: "Trades", num: true, render: (b) => `${num(b.trades)}${b.open ? `<span class="sub">${b.open} open</span>` : ""}` },
    { key: "win_rate", label: "Win rate", num: true, render: (b) => (b.win_rate == null ? DASH : pct(b.win_rate * 100, { signed: false, digits: 0 })) },
    { key: "profit_factor", label: "Profit factor", num: true, title: "Gross profit divided by gross loss", render: (b) => (isNum(b.profit_factor) ? num(b.profit_factor, 2) : DASH) },
    { key: "max_dd", label: "Max drawdown", num: true, render: (b) => (isNum(b.max_dd) ? pct(b.max_dd, { signed: false }) : DASH) },
    { key: "series", label: "Equity", sortable: false, render: (b) => spark(b.series, 88, 24) },
    { key: "net_sol", label: "Net", num: true, render: (b) => `<span class="${tone(b.net_sol)}">${esc(sol(b.net_sol, { signed: true }))}</span>` },
    { key: "gate", label: "Gate", sortValue: (b) => (b.gate.selected ? b.gate.met + (b.gate.eligible ? 10 : 0) : -1), render: (b) => gateCell(b.gate) },
  ], bots, { rowAttrs: (b) => rowOpen("bot", b.bot_id) }) : emptyNote("No bots yet", "The trainer seeds twenty strategy variants the first time the bot starts."));
}

/* ------------------------------------------------------------------ trades */

async function refreshTrades() {
  const r = await call("trades", state.tradeFilter);
  if (r.error) { $("#trades-meta").textContent = `Could not read trades: ${r.error}`; return; }
  state.cache.trades = r.trades;
  renderTrades();
}

function renderTrades() {
  $$(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.filter === state.tradeFilter)));
  if (state.cache.trades == null) return put($("#trades-table"), LOADING);
  const trades = state.cache.trades;
  $("#trades-meta").textContent = trades.length >= 300 ? "Latest 300" : `${trades.length} trade${trades.length === 1 ? "" : "s"}`;
  const emptyText = {
    all: ["No trades yet", "Every paper buy and sell lands here with why it happened, how long it was held and what it cost."],
    open: ["Nothing open", "Positions the bots are holding right now show up here."],
    closed: ["No closed trades yet", "Closed trades show the exit reason and the net result after fees."],
    reverted: ["No reverted entries", "When a simulated buy fails on chain (slippage, a price move before landing), it is recorded here with the network fee it would have cost."],
  }[state.tradeFilter];
  put($("#trades-table"), trades.length ? table("trades", [
    { key: "opened", label: "Opened", render: (t) => esc(clock(t.opened)) },
    { key: "symbol", label: "Coin", cls: "primary", render: (t) => `${esc(t.symbol)}${t.name ? `<span class="sub">${esc(t.name)}</span>` : ""}` },
    { key: "bot_id", label: "Bot", render: (t) => `${esc(t.bot_id)}<span class="sub">${esc(t.strategy)}</span>` },
    { key: "entry_reason", label: "Why it bought", cls: "reason", render: (t) => `<span title="${esc(t.entry_reason)}">${esc(t.entry_reason || DASH)}</span>` },
    { key: "exit_reason", label: "Why it sold", cls: "reason short", sortValue: (t) => t.exit_reason || t.status,
      render: (t) => (t.status === "REVERTED_ENTRY" || !t.closed ? tradeStatus(t) : `<span title="${esc(t.exit_code)}">${esc(t.exit_reason || DASH)}</span>`) },
    { key: "hold_s", label: "Held", num: true, render: (t) => esc(dur(t.hold_s)) },
    { key: "spend_sol", label: "Spent", num: true, render: (t) => esc(sol(t.spend_sol, { unit: false })) },
    { key: "net_sol", label: "Net SOL", num: true, render: (t) => `<span class="${tone(t.net_sol)}">${esc(sol(t.net_sol, { signed: true, unit: false }))}</span>` },
    { key: "roi", label: "Return", num: true, render: (t) => `<span class="${tone(t.roi)}">${esc(pct(t.roi))}</span>` },
  ], trades, { rowAttrs: (t) => rowOpen("trade", t.position_id) }) : emptyNote(...emptyText));
}

/* ------------------------------------------------------------------ coins */

async function refreshCoins() {
  const r = await call("coins");
  if (r.error) { $("#coins-meta").textContent = `Could not read coins: ${r.error}`; return; }
  state.cache.coins = r;
  renderCoins();
}

function renderCoins() {
  const r = state.cache.coins;
  if (!r) return put($("#coins-table"), LOADING);
  const m = r.market || {};
  const tiers = m.tiers || {};
  const parts = ["FOCUS", "HOT", "WARM", "COLD"].filter((k) => tiers[k]).map((k) => `${num(tiers[k])} ${k.toLowerCase()}`);
  $("#coins-meta").textContent = r.running ? [parts.join(" · "), isNum(m.sol_usd) ? `SOL ${usd(m.sol_usd)}` : ""].filter(Boolean).join("  ·  ") : "";
  if (!r.running) {
    put($("#coins-table"), emptyNote("The bot is not running", "Coins are watched live while it runs. Start it from the sidebar to see the bonding curves it is tracking."));
    return;
  }
  const coins = r.coins || [];
  const pctCell = (v) => (isNum(v) ? pct(v, { signed: false }) : `<span class="faint">${DASH}</span>`);
  put($("#coins-table"), coins.length ? table("coins", [
    { key: "symbol", label: "Coin", cls: "primary", render: (c) => `${esc(c.symbol)}${c.name ? `<span class="sub">${esc(c.name)}</span>` : ""}` },
    { key: "progress", label: "Bonding curve", render: (c) => `<span class="progress-cell">${bar(c.progress / 100, c.migrated ? "pos" : "")}<span class="num">${c.migrated ? "Done" : pct(c.progress, { signed: false, digits: 0 })}</span></span>` },
    { key: "mcap_sol", label: "Market cap", num: true, render: (c) => esc(sol(c.mcap_sol, { digits: 0 })) },
    { key: "inflow_30s", label: "Net buying, 30s", num: true, render: (c) => `<span class="${tone(c.inflow_30s)}">${esc(sol(c.inflow_30s, { signed: true, unit: false }))}</span>` },
    { key: "buyers_60s", label: "Buyers, 60s", num: true, render: (c) => num(c.buyers_60s) },
    { key: "top10", label: "Top 10 hold", num: true, render: (c) => pctCell(c.top10) },
    { key: "dev", label: "Creator holds", num: true, render: (c) => pctCell(c.dev) },
    { key: "bundled", label: "Bundled", num: true, title: "Share bought in the launch slot by bundlers", render: (c) => pctCell(c.bundled) },
    { key: "observed_s", label: "Watched", num: true, render: (c) => esc(dur(c.observed_s)) },
    { key: "audited", label: "Audit", render: (c) => (c.audited ? `<span class="badge ok">Checked</span>` : `<span class="badge off">Pending</span>`) },
  ], coins, { sort: { key: "progress", dir: "desc" }, rowAttrs: (c) => rowOpen("coin", c.mint) })
    : emptyNote("No coins yet", "New pump.fun launches stream in within seconds of starting."));
}

/* ------------------------------------------------------------------ radar */

async function refreshRadar() {
  const r = await call("radar");
  if (r.error) { $("#radar-meta").textContent = `Could not read the radar: ${r.error}`; return; }
  state.cache.radar = r;
  renderRadar();
}

function radarNote(r) {
  if (r.demo) return "This is a recording from December 23, 2026, played three times as fast. The model never learned from these coins. With the bot running you see the live market here.";
  if (!r.running || !r.screen.coins) return "";
  if (r.old) return `No news from the radar for ${dur(r.screen.age_s)}. What you see here is from then. The Health page says which part of the bot has stopped.`;
  if (!isNum(r.screen.alarm)) return "The radar's model could not be read, so it has no opinion about any coin. The bot goes on without it.";
  if (r.connected === false) return "The connection to pump.fun is down. It comes back by itself.";
  if (r.resting) return "Your internet cannot carry every trade right now, so the big feed rests for a few minutes and starts again by itself. Until then the radar only sees part of the market.";
  if (r.slow) return `Your internet is ${dur(r.behind_s)} behind. A warning comes that much later, and a crash can be over before you see it here.`;
  if (!r.whole_market) return "Listening to all of pump.fun is switched off in the settings. The radar misses most trades, so it can judge only a few coins.";
  return "";
}

function radarState(c) {
  const sub = (text, cls = "") => `<span class="sub ${cls}">${esc(text)}</span>`;
  if (c.state === "alarm") return `<span class="badge wait">Alarm</span>${sub(`rang ${dur(c.rang_s)} ago`)}`;
  if (c.state === "crashed") {
    return `<span class="badge bad">Crashed</span>${isNum(c.warned_s) ? sub(`warned ${dur(c.warned_s)} before`, "pos") : sub(isNum(c.chance) ? "no warning" : "it could not judge this one")}`;
  }
  const rang = isNum(c.rang_s) ? sub("false alarm", "warn") : "";
  if (c.state === "graduated") return `<span class="badge ok">Graduated</span>${rang}`;
  if (c.state === "gone") return `<span class="badge off">Gone quiet</span>${rang}`;
  return `<span class="badge off">Watching</span>${c.holes ? sub("trades were missed") : isNum(c.rang_s) ? sub(`calmer, rang ${dur(c.rang_s)} ago`) : ""}`;
}

// Right before the crash the chance often sinks again, and next to "warned" that looks like a mistake
const radarChance = (c) => (c.state === "crashed" && isNum(c.highest) ? c.highest : c.chance);
// The alarm moves with the market, but every coin keeps the level it was born with
const radarLevel = (c, screen) => (isNum(c.alarm) ? c.alarm : screen.alarm);

function radarSuspects(c) {
  if (!c.suspects) return `<span class="faint">${isNum(c.suspects) ? "none" : DASH}</span>`;
  return `${num(c.suspects)}<span class="sub">${isNum(c.right) ? `${num(c.right)} sold in it` : `of ${num(c.wallets)}`}</span>`;
}

function radarStats(s) {
  const h = s.hour;
  const since = Math.min(3600, Date.now() / 1000 - s.since);
  const last = since >= 3570 ? "last hour" : since < 60 ? "just started" : `last ${num(since / 60)} min`;
  const small = (text) => `<small>${esc(text)}</small>`;
  return [
    ["Coins watched now", `${num(s.watching)}${s.ringing ? small(`${num(s.ringing)} ringing`) : ""}`],
    [`Alarms, ${last}`, num(h.alarms)],
    [`Crashes, ${last}`, `${num(h.crashes)}${h.blind ? small(`+${num(h.blind)} not judged`) : ""}`, h.blind ? "Not judged: the bot missed the launch or some of the trades" : ""],
    ["Warned in time", h.crashes ? `${num(h.warned)} of ${num(h.crashes)}${isNum(h.before_s) ? small(`typically ${dur(h.before_s)}`) : ""}` : DASH],
    ["False alarms", `${num(h.false)}${h.normal ? small(`${pct((100 * h.false) / h.normal, { signed: false })} of ${num(h.normal)} coins`) : ""}`, "Coins that rang and then ended without a crash, out of all that ended without one"],
  ].map(([k, v, tip]) => `<div${tip ? ` data-tip="${esc(tip)}"` : ""}><dt>${esc(k)}</dt><dd>${v}</dd></div>`).join("");
}

// the AI that trades: what it knows, and if its paper trades end like it promised
function pilotLearned(r) {
  const p = r.pilot;
  if (!p) return "";
  if (p.error) return `<div><dt>The AI pilot</dt><dd class="small">Could not be read: ${esc(p.error)}</dd></div>`;
  const t = p.reality, e = t && t.earned, small = (text) => `<small>${esc(text)}</small>`;
  return [
    ["The AI pilot has learned from", `${num(p.coins)} coins${small(p.stumbled ? `the last training stumbled: ${p.stumbled}` : p.last ? (p.last.used ? "the last training made it better" : "the last training didn't beat it") : "the ones it came with")}`],
    ["What it looks at", p.senses ? esc(p.senses) + small("the training picks that") : "The coin and the radar"],
    ["New coins for the pilot", !r.learns ? "Learning is off" : !isNum(p.waiting) ? "Counting" : `<span class="radar-wait">${num(p.waiting)} of ${num(p.needed)}${bar(p.waiting / p.needed, p.waiting >= p.needed ? "pos" : "")}</span>`],
    ["Its paper trades", t && t.trades ? `<span class="${tone(t.average)}">${esc(pct(t.average))}</span> on average${small(`${num(t.trades)} trades${t.pickier > 0 ? ", worse than promised, so it's pickier now" : ""}`)}` : "None yet"],
    ["Bigger bets", !e || e.coins < e.needed ? `Not yet${small(`${num(e ? e.coins : 0)} of ${num(e ? e.needed : 20)} coins on paper`)}`
      : `${e.may_bet ? "Earned" : "Not earned"}${small(`the last ${num(e.coins)} coins made ${pct(e.average)}${e.may_bet ? ", but it needs a proven profit too" : ""}`)}`],
  ].map(([a, b]) => `<div><dt>${esc(a)}</dt><dd>${b}</dd></div>`).join("");
}

function radarLearned(r) {
  const k = r.learned;
  if (k.error) return `<div><dt>What it has learned</dt><dd class="small">Could not be read: ${esc(k.error)}</dd></div>`;
  const last = k.last[0];
  const small = (text) => `<small>${esc(text)}</small>`;
  return [
    ["Has learned from", `${num(k.coins)} coins${small(`${num(k.crashes)} crashed`)}`],
    ["Last training", last ? clock(last.ts * 1000) : "Not yet"],
    ["Result", last ? (last.used ? "New model took over" : "Old model stays") : "Still the original model"],
    ["New crashes collected", !r.learns ? "Learning is off" : !isNum(k.waiting) ? "Counting" : `<span class="radar-wait">${num(k.waiting)} of ${num(k.needed)}${bar(k.waiting / k.needed, k.waiting >= k.needed ? "pos" : "")}</span>`],
    ["More", `<button class="link" data-open="rounds" data-id="radar">How it learns</button>`],
  ].map(([a, b]) => `<div><dt>${esc(a)}</dt><dd>${b}</dd></div>`).join("");
}

function renderRadar() {
  const r = state.cache.radar;
  $$("[data-radar]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.radar === state.radarOrder)));
  if (!r) return put($("#radar-table"), LOADING);
  const s = r.screen;
  const live = r.running && s.coins;
  $("#radar-meta").textContent = live ? [isNum(s.alarm) ? `Alarm for new coins above ${pct(s.alarm, { signed: false })}` : "", `updated ${dur(s.age_s)} ago`].filter(Boolean).join(" · ") : "";
  const note = radarNote(r);
  put($("#radar-note"), note ? `<p class="warn-note">${esc(note)}</p>` : "");
  put($("#radar-stats"), live ? radarStats(s) : "");
  put($("#radar-learned"), radarLearned(r));
  put($("#pilot-learned"), pilotLearned(r));
  const graduates = (live && s.graduates) || [];
  $(".radar-tabs").hidden = !live || !(s.coins.length || graduates.length);
  if (!live) {
    const starting = r.running && r.up_s < 90;
    put($("#radar-table"), !r.running ? emptyNote("The bot is not running", "The radar listens while it runs. Start it from the sidebar and new coins show up here within seconds.")
      : starting ? emptyNote("Starting up", "The radar begins with the next coin that is launched. That takes a few seconds.")
        : emptyNote("No word from the radar yet", "The part of the bot that listens to the market has not reported. The Health page says if it is running."));
    return;
  }
  if (state.radarOrder === "graduates") return put($("#radar-table"), graduatesTable(graduates));
  const over = (c) => isNum(c.ended_s);
  const coins = state.radarOrder === "ended" ? s.coins.filter(over).sort((a, b) => a.ended_s - b.ended_s)
    : state.radarOrder === "newest" ? s.coins.filter((c) => !over(c)).sort((a, b) => a.age_s - b.age_s) : s.coins;
  put($("#radar-table"), coins.length ? table("radar", [
    { key: "symbol", label: "Coin", cls: "primary", render: (c) => `${esc(c.symbol)}${c.name ? `<span class="sub">${esc(c.name)}</span>` : ""}` },
    { key: "chance", label: "Chance of a crash", title: "The thin line is the coin's alarm level. For a crashed coin this is the highest it ever was", render: (c) => (isNum(radarChance(c))
      ? `<span class="progress-cell">${bar(radarChance(c) / 100, radarChance(c) > radarLevel(c, s) ? "neg" : "", radarLevel(c, s) / 100)}<span class="num">${pct(radarChance(c), { signed: false, digits: 0 })}</span></span>`
      : `<span class="faint">${c.holes ? "Cannot say" : c.trades < 8 ? "Too few trades" : "Not looked yet"}</span>`) },
    { key: "state", label: "State", render: radarState },
    { key: "suspects", label: "Suspected wallets", num: true, title: "Wallets that probably belong to the same person. Looked up once a coin rings.", render: radarSuspects },
    { key: "age_s", label: "Age", num: true, render: (c) => esc(dur(c.age_s)) },
    { key: "progress", label: "Bonding curve", render: (c) => `<span class="progress-cell">${bar(c.progress / 100, c.state === "graduated" ? "pos" : "")}<span class="num">${c.state === "graduated" ? "Done" : pct(c.progress, { signed: false, digits: 0 })}</span></span>` },
    { key: "trades", label: "Trades", num: true, render: (c) => num(c.trades) },
    { key: "wallets", label: "Wallets", num: true, render: (c) => num(c.wallets) },
  ], coins, { rowAttrs: (c) => rowOpen("radar", c.mint) })
    : state.radarOrder === "ended" ? emptyNote("Nothing has ended yet", "Coins that crashed, graduated or rang for nothing stay here for ten minutes.")
      : emptyNote("Listening", "No new coin yet. pump.fun launches one every few seconds."));
}

/* ---- after graduation: 48 of 136 pools were emptied, 40 of them in the shaded minutes (paper/results.md) */
const CLOCK_MIN = 20;
const DANGER_MIN = [4, 13];

function graduateClock(c) {
  const at = (min) => `${Math.min(100, (100 * min) / CLOCK_MIN).toFixed(1)}%`;
  const gone = isNum(c.emptied_s);
  const text = gone ? `<span class="sub neg">emptied after ${esc(dur(c.emptied_s))}</span>` : `<span class="sub">${esc(dur(c.age_s))}</span>`;
  return `<span class="grad-clock"><i style="left:${at(DANGER_MIN[0])};width:${at(DANGER_MIN[1] - DANGER_MIN[0])}"></i><b class="${gone ? "neg" : ""}" style="left:${at((gone ? c.emptied_s : c.age_s) / 60)}"></b></span>${text}`;
}

function graduatesTable(coins) {
  if (!coins.length) return emptyNote("No new graduates", "Coins that fill their curve show up here for 20 minutes.");
  return `<p class="grad-note">48 of 136 graduates I checked were emptied, most of them in the shaded minutes. Before that pump.fun itself buys the coin.</p>${table("graduates", [
    { key: "symbol", label: "Coin", cls: "primary", render: (c) => `${esc(c.symbol || "Unnamed")}${c.name ? `<span class="sub">${esc(c.name)}</span>` : ""}` },
    { key: "age_s", label: "Since graduation", render: graduateClock },
    { key: "sol", label: "SOL in the pool", num: true, render: (c) => num(c.sol) },
    { key: "change", label: "Price", num: true, render: (c) => `<span class="${c.change < 0 ? "neg" : "pos"}">${pct(c.change, { digits: 0 })}</span>` },
    { key: "radar", label: "Radar before", num: true, title: "The highest chance of a crash that the radar saw before it graduated", render: (c) => (isNum(c.radar) ? `<span class="${c.rang ? "warn" : ""}">${pct(c.radar, { signed: false, digits: 0 })}</span>` : DASH) },
  ], coins)}`;
}

/* how the chance went up and down, with the alarm level as a dashed line */
function radarPath(c, alarm) {
  const path = c.path || [];
  if (path.length < 2) return "";
  const [W, H, right] = [412, 96, 30];
  const t0 = path[0][0];
  const t1 = Math.max(t0 + 1, path[path.length - 1][0]);
  const x = (t) => ((t - t0) / (t1 - t0)) * (W - right);
  const y = (v) => 4 + (1 - v / 100) * (H - 22);
  const line = path.map(([t, v], i) => `${i ? "L" : "M"}${x(t).toFixed(1)} ${y(v).toFixed(1)}`).join("");
  return `<svg class="radar-path" viewBox="0 0 ${W} ${H}" role="img" aria-label="Chance of a crash over the coin's life">
    <path class="level" d="M0 ${y(alarm).toFixed(1)}H${W - right}"/><text x="${W}" y="${(y(alarm) + 4).toFixed(1)}" text-anchor="end">alarm</text>
    <path d="${line}"/><text x="0" y="${H - 2}">${esc(dur(t0))} old</text><text x="${W - right}" y="${H - 2}" text-anchor="end">${esc(dur(t1))}</text></svg>`;
}

function radarDetail(mint) {
  const r = state.cache.radar;
  const c = r && ((r.screen.coins || []).find((x) => x.mint === mint));
  if (!c) return emptyNote("No longer on the screen", "Most coins die within minutes. The radar shows the most dangerous and the newest ones, and for ten minutes how the alarms turned out.");
  $("#drawer-title").textContent = c.name ? `${c.symbol} · ${c.name}` : c.symbol;
  const alarm = radarLevel(c, r.screen);
  const p = (v) => (isNum(v) ? pct(v, { signed: false }) : DASH);
  const big = { crashed: "Crashed", graduated: "Graduated", gone: "Gone quiet" }[c.state] || (isNum(c.chance) ? pct(c.chance, { signed: false }) : "No opinion yet");
  let story;
  if (c.state === "crashed") {
    story = `${num(c.sold)} wallets sold in the same block, ${dur(c.age_s)} after the launch${isNum(c.fell_to) ? `. The curve fell from ${p(c.progress)} to ${p(c.fell_to)}` : ""}.`;
    story += isNum(c.warned_s) ? ` The radar had warned ${dur(c.warned_s)} before.` : isNum(c.chance) ? " The radar had not warned." : " The radar could not judge it, because trades were missed.";
  } else if (c.state === "graduated" || c.state === "gone") {
    story = `${c.state === "graduated" ? "It filled its curve and moved to PumpSwap." : "Nobody trades it any more, so the bot stopped following it."}${isNum(c.rang_s) ? " The alarm was a false one." : ""}`;
  } else if (c.holes) story = "Some of its trades were missed. The radar only judges coins it knows completely.";
  else if (!isNum(c.chance)) story = "The radar needs at least 8 trades to say something.";
  else if (c.chance > alarm) story = `chance that one person is about to crash it. That is above the alarm level of ${p(alarm)}.`;
  else story = `chance that one person is about to crash it. The alarm level is ${p(alarm)}.`;
  const rows = [
    ["Highest chance so far", p(c.highest)],
    ...(isNum(c.rang_s) ? [["Rang", `${esc(dur(c.rang_s))} ago`]] : []),
    ["Suspected wallets", isNum(c.suspects) ? `${num(c.suspects)}${isNum(c.right) ? `<span class="faint"> · ${num(c.right)} of them sold in the crash</span>` : ""}` : `<span class="faint">Looked up once it rings</span>`],
    ["Wallets that traded it", num(c.wallets)], ["Trades", num(c.trades)],
    ["Bonding curve", `${p(c.progress)}${c.state === "crashed" && isNum(c.fell_to) ? `<span class="faint"> before the crash</span>` : ""}`],
    [isNum(c.ended_s) ? "Lived for" : "Age", esc(dur(c.age_s))],
  ];
  return `<div class="big-line">${esc(big)}</div><p class="muted" style="margin-top:4px">${esc(story)}</p>
    ${radarPath(c, alarm)}<h3 class="section-title">What the radar sees</h3>${kv(rows)}${linkRow(c.mint)}`;
}

function radarRounds() {
  const r = state.cache.radar;
  if (!r || r.learned.error) return emptyNote("Nothing to show", "What the radar has learned could not be read.");
  $("#drawer-title").textContent = "How the radar learns";
  const k = r.learned;
  const score = (v) => (isNum(v) ? num(v, 3) : DASH);
  const warns = (x, n) => (x.caught ? `<span class="sub">warns of ${pct(100 * x.caught[n], { signed: false, digits: 0 })}</span>` : "");
  return `<p class="muted">Every coin the bot watched to its end becomes an example. After ${num(k.needed)} new crashes it trains a new model, and both judge the newest crashes, which neither has seen. The new one takes over only if it clearly wins and also warns of at least as many crashes.</p>
    <h3 class="section-title">The model in use</h3>${kv([
      ["Where it is from", k.own ? "Trained by the bot on this PC" : "Came with the bot"],
      ["Learned from", `${num(k.coins)} coins<span class="faint"> · ${num(k.crashes)} of them crashed</span>`],
      ["Alarm above", isNum(r.screen.alarm) ? `${pct(r.screen.alarm, { signed: false })}<span class="faint"> for coins born now, it moves with the market</span>` : pct(k.alarm, { signed: false })],
      ...(k.promise ? [["False alarms by design", `${pct(k.promise, { signed: false, digits: 0 })}<span class="faint"> of normal coins in the long run</span>`]] : []),
      ["New crashes waiting", r.learns ? `${num(k.waiting)} of ${num(k.needed)}` : `${num(k.waiting)}<span class="warn"> · learning is off in the settings</span>`],
    ])}
    <h3 class="section-title">Rounds of training</h3>${k.last.length ? `${table("rounds", [
      { key: "ts", label: "When", render: (x) => esc(clock(x.ts * 1000)) },
      { key: "crashes", label: "Learned from", num: true, render: (x) => `${num(x.crashes)}<span class="sub">crashes</span>` },
      { key: "old", label: "Old", num: true, render: (x) => `${score(x.old)}${warns(x, 0)}` },
      { key: "new", label: "New", num: true, render: (x) => `${score(x.new)}${warns(x, 1)}` },
      { key: "used", label: "Result", render: (x) => (x.used ? `<span class="badge ok">Took over</span>` : `<span class="badge off">Old one stays</span>`) },
    ], k.last, { sortable: false, compact: true })}<p class="faint" style="margin-top:8px">${num(k.rounds)} round${k.rounds === 1 ? "" : "s"} so far, the new model won ${num(k.won)}. Score: 0.5 is guessing, 1 is perfect.</p>`
    : emptyNote("Not trained here yet", `The first round starts by itself after ${num(k.needed)} new crashes.`)}`;
}

/* ------------------------------------------------------------------ health */

const CREDIT_NAME = { blockhash: "Blockhash", poll: "Curve polling", simulate: "Simulation", history: "Trade history", audit: "Coin audits", ws: "Streams", send: "Sending", misc: "Other" };
const ROLE_NAME = { supervisor: "Supervisor", market: "Market data", engine: "Trading engine", trainer: "Trainer" };
const roleName = (r) => ROLE_NAME[r] || (r.startsWith("math") ? `Signals ${Number(r.slice(4)) + 1}` : human(r));
const STAT_NAME = {
  entries: "Paper entries opened", reflex: "Instant exits (creator or whale sold)", entry_reverted: "Entries reverted on chain",
  entry_failed: "Entries that failed to simulate", entry_dropped: "Entries dropped in transit (simulated)",
  skip_concurrency: "Skipped: too many open positions", skip_daily_loss: "Skipped: daily loss limit", skip_size: "Skipped: position too small",
  skip_whale_holder: "Skipped: one wallet holds too much", skip_holder_group: "Skipped: big wallets could dump together", skip_tested_sale: "Skipped: a big wallet was testing its sale",
  skip_venue: "Skipped: venue not supported yet", skip_paused: "Skipped: entries paused", skip_safe_mode: "Skipped: safe mode", skip_starting: "Skipped: engine starting",
};

function kv(rows) {
  return `<dl class="kv">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join("")}</dl>`;
}

async function refreshHealth() {
  const r = await call("health");
  if (r.error) { $("#health-meta").textContent = `Could not read health: ${r.error}`; return; }
  state.cache.health = r;
  renderHealth();
}

function renderHealth() {
  const h = state.cache.health;
  if (!h) return put($("#health-body"), LOADING);
  const e = h.engine || {};
  const m = h.market || {};
  const t = h.trainer || {};
  const running = h.running;
  $("#health-meta").textContent = running ? "" : "Not running. Showing what was saved on the last run.";

  const procs = h.processes || [];
  const processes = procs.length ? table("procs", [
    { key: "role", label: "Process", cls: "primary", render: (p) => esc(roleName(p.role)) },
    { key: "pid", label: "PID", num: true, render: (p) => esc(p.pid) },
    { key: "age_s", label: "Last heartbeat", num: true, render: (p) => (isNum(p.age_s) ? `${p.age_s.toFixed(p.age_s < 10 ? 1 : 0)}s ago` : DASH) },
    { key: "restarts", label: "Restarts", num: true, render: (p) => num(p.restarts) },
    { key: "ok", label: "State", render: (p) => (p.ok ? `<span class="badge ok">Healthy</span>` : `<span class="badge bad">Not responding</span>`) },
  ], procs, { sortable: false, compact: true }) : emptyNote("Not running", "Start the bot to see its processes. Each one restarts on its own if it crashes or hangs.");

  const conn = (ok, stalls) => (running ? `${ok ? "Connected" : `<span class="warn">Reconnecting</span>`}${stalls ? `<span class="faint"> · ${num(stalls)} stall${stalls > 1 ? "s" : ""} recovered</span>` : ""}` : DASH);
  const feeds = kv([
    ["PumpPortal stream", conn(m.pumpportal_connected, m.pumpportal_stalls)],
    ["All of pump.fun", running ? `${conn(m.public_logs_connected, m.public_logs_stalls)}<span class="faint"> · free, ${num((m.public_logs_mb || 0) / 1000, 2)} GB so far</span>` : DASH],
    ["Behind the chain", running && isNum(m.behind_s) ? `${num(m.behind_s, 1)} s${m.behind_s >= 5 ? `<span class="warn"> · no new trades until it catches up</span>` : ""}${m.market_rests ? `<span class="warn"> · your internet is too slow, the big feed rests</span>` : ""}` : DASH],
    ["Helius stream", running && m.has_key === false ? `<span class="faint">Not used, no key</span>` : conn(m.helius_connected, m.helius_stalls)],
    ["RPC failovers", running ? `${num((m.rpc_failovers || 0) + (e.rpc_failovers || 0))}<span class="faint"> to the public RPC</span>` : DASH],
    ["Curve poll interval", isNum(m.poll_interval_s) ? `${m.poll_interval_s}s` : DASH],
    ["Coins followed from birth", isNum(m.followed) ? `${num(m.followed)}${m.discovered ? `<span class="faint"> · ${num(m.discovered)} older ones found</span>` : ""}` : DASH],
    ["Known crash wallets", isNum(m.crew_wallets) ? `${num(m.crew_wallets)}${m.crews_known === false ? `<span class="warn"> · still learning, no buys yet</span>` : ""}` : DASH],
    ["Audit queue", isNum(m.audit_queue) ? num(m.audit_queue) : DASH],
    ["Latest slot", isNum(m.slot) ? num(m.slot) : DASH],
  ]);

  const credits = (h.credits || []).filter((c) => c.cap > 0 || c.used > 0);
  const creditRows = credits.length
    ? `<div>${credits.map((c) => {
      const f = c.cap ? c.used / c.cap : 0;
      return `<div class="credit-row"><span>${esc(CREDIT_NAME[c.name] || human(c.name))}</span>${bar(f, f > 1 ? "neg" : f > 0.8 ? "warn" : "")}<span class="num">${compact(c.used)} <span class="faint">of ${compact(c.cap)}</span></span></div>`;
    }).join("")}</div>`
    : emptyNote("No usage yet today", "Helius credits are counted per part of the bot and reset at midnight UTC.");

  const snaps = t.snapshots || {};
  const labelled = ["rug", "graduated", "held"].reduce((s, k) => s + (snaps[k] || 0), 0);
  const evo = t.last_evolution;
  const learning = kv([
    ["Generation", num(h.generation || 1)],
    ["Last evolution", t.last_evolution_day ? `${esc(t.last_evolution_day)}${evo ? `<span class="faint"> · ${evo.elites.length} kept, ${evo.culled.length} replaced</span>` : ""}` : "Not yet"],
    ["Next evolution", `Daily at ${esc(evolveTimeLocal())}`],
    ["Rug model", esc(t.model || DASH)],
    ["Last refit", esc(t.last_refit || "Not yet")],
    ["Labelled outcomes", `${num(labelled)}<span class="faint"> · ${num(snaps.rug || 0)} rugs, ${num(snaps.graduated || 0)} graduated, ${num(snaps.None || 0)} waiting</span>`],
    ["Tracked wallets", `${num((h.wallets && h.wallets.n) || 0)}${h.wallets && h.wallets.bait ? `<span class="faint"> · ${num(h.wallets.bait)} flagged as bait</span>` : ""}`],
    ["Last backup", esc(t.last_backup || "Not yet")],
    ...Object.entries(t.entry_models || {}).map(([k, m]) => [`Entry model: ${human(k)}`, `${num(m.trades)} trades · ${m.trusted ? `<span class="pos">gating entries</span>` : esc(m.status || "observing")}${isNum(m.auc) ? `<span class="faint"> · AUC ${num(m.auc, 2)}</span>` : ""}`]),
    ["Shared memory notes", t.vault_notes ? `${num(t.vault_notes)} bot notes in memory/` : "Written every 15 minutes"],
  ]);

  const safety = kv([
    ["New entries", !running ? DASH : e.safe_mode ? `<span class="neg">Stopped (safe mode)</span>` : e.paused ? `<span class="warn">Paused</span>` : "Allowed"],
    ["Paper buys simulated on", esc(e.paper_buys || DASH)],
    ["Simulation drift", isNum(e.drift_checks) ? `${num(e.drift_events)} of ${num(e.drift_checks)} checks${e.drift_events ? `<span class="faint"> · last: ${esc(e.last_drift)}</span>` : ""}` : DASH],
    ["Program upgrades seen", isNum(e.upgrades_seen) ? num(e.upgrades_seen) : DASH],
    ["Blockhash age", isNum(e.blockhash_age_s) ? `${e.blockhash_age_s}s` : DASH],
    ["Landing-delay samples", isNum(e.landing_samples) ? num(e.landing_samples) : DASH],
  ]);

  const br = h.brain || {};
  const providers = (br.llm_providers || []);
  const ai = providers.length ? table("ai", [
    { key: "provider", label: "AI", cls: "primary", render: (p) => `${esc(human(p.provider))}<span class="sub">${esc(p.model)}</span>` },
    { key: "keys", label: "Keys", num: true, render: (p) => `${num(p.keys)}${p.keys_resting ? `<span class="sub">${num(p.keys_resting)} resting</span>` : ""}` },
    { key: "calls", label: "Calls", num: true, render: (p) => num(p.calls) },
    { key: "latency_ms", label: "Last answer", num: true, render: (p) => (p.latency_ms ? `${num(p.latency_ms)} ms` : DASH) },
    { key: "error", label: "State", render: (p) => (p.error && p.error.startsWith("standby") ? `<span class="badge" title="${esc(p.error)}">Standby</span>`
      : p.error ? `<span class="warn" title="${esc(p.error)}">${esc(p.error.slice(0, 48))}</span>` : `<span class="badge ok">Ready</span>`) },
  ], providers, { sortable: false, compact: true }) : emptyNote(running ? "Hype brain starting" : "Not running", "Fast jobs go to Groq, smart jobs to Claude or Gemini when their keys are in .env, local Qwen only as a fallback.");
  const hype = kv([
    ["Coins scored", num((br.stats || {}).scored || 0)],
    ["Hype scores sent to the bots", num((br.stats || {}).published || 0)],
    ["AI reads of posts", num((br.stats || {}).llm_reads || 0)],
    ["Coin mentions, last hour", num(br.mentions_last_hour || 0)],
    ["RugCheck lookups", num((br.stats || {}).rugcheck_calls || 0)],
    ["Telegram channels", br.telegram && br.telegram.configured ? (br.telegram.connected ? "Listening" : `<span class="warn">${esc(br.telegram.problem || "connecting")}</span>`) : "Not set up"],
  ]);
  const ss = h.social_sources || {};
  const OUTCOME = { graduated: "pos", pumped: "pos", dumped: "neg", late: "faint", flat: "muted", unknown: "faint", waiting: "faint" };
  const callers = (ss.sources || []).length ? table("callers", [
    { key: "source", label: "Who posted", cls: "primary", render: (x) => esc(x.source) },
    { key: "leads", label: "Coins", num: true, render: (x) => num(x.leads) },
    { key: "hits", label: "Went up", num: true, render: (x) => `${num(x.hits)}<span class="sub">of ${num(x.labelled)}</span>` },
    { key: "dumped", label: "Dumped", num: true, render: (x) => (x.dumped ? `<span class="neg">${num(x.dumped)}</span>` : "0") },
    { key: "late", label: "Late", num: true, render: (x) => num(x.late) },
    { key: "score", label: "Track record", num: true, render: (x) => `${num(100 * x.score, 0)}%` },
  ], ss.sources, { sortable: false, compact: true }) : emptyNote("No leads yet", "Every coin mentioned in your Telegram channels or promoted on DEX Screener becomes a lead. Two hours later the bot checks what the coin did and builds each poster's track record.");
  const leadRows = (ss.recent || []).length ? `<div>${ss.recent.map((l) => `<div class="log-line"><time>${esc(clock(l.ts))}</time><span>${esc(l.symbol)} from ${esc(l.source)}${isNum(l.progress) ? ` at ${num(l.progress, 0)}%` : ""}: <span class="${OUTCOME[l.outcome] || ""}">${esc(l.outcome)}</span></span></div>`).join("")}</div>` : "";
  const learnButtons = `<div class="action-row">${[["refit", "Refit models now"], ["lessons", "Write lessons now"], ["write_memory", "Write memory now"],
    ["import_wallets", "Import smart wallets"], ["harvest", "Score wallets"], ["review", "Run AI review now"], ["evolve", "Run evolution now"]]
    .map(([a, l]) => `<button class="btn small" data-action="${a}">${esc(l)}</button>`).join("")}</div>`;
  const stats = Object.entries(e.stats || {}).sort((a, b) => b[1] - a[1]);
  const decisions = stats.length ? kv(stats.map(([k, v]) => [STAT_NAME[k] || human(k), num(v)])) : emptyNote("No decisions yet", "Each signal the engine accepts or skips is counted here, with the reason.");

  const alerts = (h.alerts || []).length
    ? `<div>${h.alerts.map((a) => `<div class="log-line"><time>${esc(clock(a.ts_ms))}</time><span><strong class="warn">${esc(a.title)}</strong>${a.detail ? ` · ${esc(a.detail)}` : ""}</span></div>`).join("")}</div>`
    : emptyNote("No alerts", "Safe mode, program upgrades and repeated crashes are reported here.");
  const errors = (h.errors || []).length
    ? `<div>${h.errors.map((l) => `<div class="log-line"><time>${esc(l.time)}</time><span>${esc(l.text)}</span></div>`).join("")}</div>`
    : emptyNote("No recent errors", "Errors from the log files show up here.");

  put($("#health-body"), `<div class="cols">
      <div><h2 class="section-title">Processes</h2>${processes}<h2 class="section-title">Data feeds</h2>${feeds}<h2 class="section-title">Who calls coins: track records</h2><p class="muted" style="margin-bottom:8px">A post is a lead, never a buy. Two hours after a coin is posted the bot checks what it did; posters who keep calling dumps or already-graduated coins stop producing leads.</p>${callers}${leadRows}<h2 class="section-title">Safety</h2>${safety}<h2 class="section-title">Alerts</h2>${alerts}</div>
      <div><h2 class="section-title">Helius credits today${isNum(h.ws_mb) ? `<span class="faint"> · ${h.ws_mb} MB streamed</span>` : ""}</h2>${creditRows}<h2 class="section-title">Learning</h2>${learning}${learnButtons}<h2 class="section-title">AI</h2>${ai}<h2 class="section-title">Hype brain</h2>${hype}<h2 class="section-title">Entry decisions this run</h2>${decisions}<h2 class="section-title">Recent errors</h2>${errors}
        <div class="row-actions"><button class="btn small" data-folder="logs">${icon("folder")}Open logs</button><button class="btn small" data-folder="backups">${icon("folder")}Open backups</button></div></div>
    </div>`);
}

/* ------------------------------------------------------------------ costs */

async function refreshCosts() {
  const r = await call("costs");
  if (r.error) { $("#costs-meta").textContent = `Could not read costs: ${r.error}`; return; }
  state.cache.costs = r;
  renderCosts();
}

function creditChart(days, budget) {
  if (!days.length) return emptyNote("No credit history yet", "Daily Helius usage is recorded here once the bot has run.");
  const w = 560, h = 150, padB = 20, padT = 8;
  const max = Math.max(budget || 0, ...days.map((d) => d.credits || 0)) * 1.1 || 1;
  const slot = w / Math.max(days.length, 14);
  const bw = Math.min(28, slot * 0.62);
  const y = (v) => padT + (1 - v / max) * (h - padT - padB);
  const bars = days.map((d, i) => {
    const x = i * slot + (slot - bw) / 2;
    const top = y(d.credits || 0);
    const over = budget && d.credits > budget;
    return `<rect class="bar-rect${over ? " over" : ""}" x="${x.toFixed(1)}" y="${top.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(1, h - padB - top).toFixed(1)}" rx="2" data-tip="${esc(`${d.day}: ${num(d.credits)} credits`)}"/>
      <text x="${(x + bw / 2).toFixed(1)}" y="${h - 4}" text-anchor="middle">${esc(d.day.slice(5).replace("-", "/"))}</text>`;
  }).join("");
  const by = y(budget || 0).toFixed(1);
  return `<div class="bars"><svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${bars}${budget ? `<line class="budget" x1="0" x2="${w}" y1="${by}" y2="${by}"/><text x="${w}" y="${(Number(by) - 5).toFixed(1)}" text-anchor="end">Daily budget ${compact(budget)}</text>` : ""}</svg></div>`;
}

function renderCosts() {
  const c = state.cache.costs;
  if (!c) return put($("#costs-body"), LOADING);
  const rate = state.status && state.status.sol_usd;
  $("#costs-meta").textContent = `${num(c.trades)} closed trade${c.trades === 1 ? "" : "s"}`;
  const usdLine = (v) => (isNum(rate) && isNum(v) ? `<span class="faint"> · ${usd(v * rate)}</span>` : "");
  const spend = (c.spend || []).filter((s) => s.usd || s.sol || s.units);
  put($("#costs-body"), `
    <div class="cost-head">
      <div><div class="headline-value">${esc(sol(c.total_costs_sol, { unit: false }))}<span class="unit">SOL</span></div>
        <p class="headline-caption">What these paper trades would have paid live. Already subtracted from profit.</p></div>
      <div><div class="big-line">${esc(isNum(c.cost_pct_of_volume) ? pct(c.cost_pct_of_volume, { signed: false, digits: 2 }) : DASH)}</div><p class="headline-caption">of volume traded</p></div>
      <div><div class="big-line">${esc(sol(c.cost_per_trade_sol))}</div><p class="headline-caption">per trade</p></div>
    </div>
    <div class="cols">
      <div><h2 class="section-title">Where it goes</h2>${kv([
        ["pump.fun fees", `${esc(sol(c.curve_fees_sol))}${usdLine(c.curve_fees_sol)}`],
        ["Network fees", `${esc(sol(c.network_fees_sol))}${usdLine(c.network_fees_sol)}`],
        ["Priority tips", `${esc(sol(c.tips_sol))}${usdLine(c.tips_sol)}`],
        ["Total", `<strong>${esc(sol(c.total_costs_sol))}</strong>${usdLine(c.total_costs_sol)}`],
        ["Volume traded", esc(sol(c.volume_sol))],
        ["Net result after costs", `<span class="${tone(c.net_sol)}">${esc(sol(c.net_sol, { signed: true }))}</span>`],
      ])}
      <h2 class="section-title">Paid services</h2>${spend.length ? table("spend", [
        { key: "day", label: "Day" },
        { key: "service", label: "Service", cls: "primary", render: (s) => esc(human(s.service)) },
        { key: "units", label: "Units", num: true, render: (s) => num(s.units) },
        { key: "usd", label: "USD", num: true, render: (s) => usd(s.usd) },
        { key: "sol", label: "SOL", num: true, render: (s) => esc(sol(s.sol, { unit: false })) },
      ], spend, { sortable: false, compact: true }) : emptyNote("Nothing paid so far", "PumpPortal trade streams, AI calls and any other paid service are logged here by day.")}
      </div>
      <div><h2 class="section-title">Helius credits by day</h2>${creditChart(c.credit_days || [], c.credit_budget)}
        <p class="faint" style="margin-top:10px">The free plan allows about one million credits a month. The bot keeps each day under its budget and slows its own polling when it gets close.</p></div>
    </div>`);
}

/* ------------------------------------------------------------------ drawer */

async function openDrawer(kind, id) {
  const fresh = !state.drawer;
  state.drawer = { kind, id };
  const drawer = $("#drawer");
  drawer.hidden = false;
  drawer.classList.remove("closing");
  if (fresh) { drawer.classList.remove("opening"); void drawer.offsetWidth; drawer.classList.add("opening"); }
  $("#drawer-title").textContent = kind === "bot" ? id : "Loading";
  put($("#drawer-body"), `<p class="skeleton">Loading</p>`);
  markActiveRows();
  await refreshDrawer();
  $("#drawer-close").focus({ preventScroll: true });
}

function closeDrawer() {
  if (!state.drawer) return;
  state.drawer = null;
  const drawer = $("#drawer");
  drawer.classList.remove("opening");
  drawer.classList.add("closing");
  const done = () => { if (!state.drawer) drawer.hidden = true; drawer.classList.remove("closing"); };
  drawer.addEventListener("transitionend", done, { once: true });
  setTimeout(done, 400);
  markActiveRows();
}

function markActiveRows() {
  $$("[data-open]").forEach((el) => {
    const on = state.drawer && el.dataset.open === state.drawer.kind && el.dataset.id === state.drawer.id;
    el.classList.toggle("active", Boolean(on));
  });
}

async function refreshDrawer() {
  const d = state.drawer;
  if (!d) return;
  let html = "";
  if (d.kind === "bot") html = await botDetail(d.id);
  else if (d.kind === "trade") html = await tradeDetail(d.id);
  else if (d.kind === "coin") html = coinDetail(d.id);
  else if (d.kind === "radar") html = radarDetail(d.id);
  else if (d.kind === "rounds") html = radarRounds();
  else if (d.kind === "decision") html = await decisionDetail(d.id);
  else if (d.kind === "training") html = await trainingDetail(d.id);
  if (state.drawer === d) put($("#drawer-body"), html);
}

function fmtCheck(c) {
  const v = c.value;
  switch (c.fmt) {
    case "h": return [`${num(v, 1)} h`, `need ${num(c.target)} h`];
    case "n": return [num(v), `need ${num(c.target)}`];
    case "x": return [isNum(v) ? num(v, 2) : DASH, `need ${c.label.includes("worst") ? "above" : "at least"} ${num(c.target, 2)}`];
    case "pct_max": return [pct(v, { signed: false }), `must stay under ${pct(c.target, { signed: false, digits: 0 })}`];
    case "pct": return [pct(v), `need at least ${pct(c.target, { digits: 0 })}`];
    default: return [plainValue(v), plainValue(c.target)];
  }
}

async function botDetail(id) {
  const b = await call("bot", id);
  if (b.error) return emptyNote("Could not load this bot", b.error);
  $("#drawer-title").textContent = b.bot_id;
  const g = b.gate;
  let gate;
  if (!g.selected) {
    gate = `<p class="muted">The 50-hour paper clock has not started. It starts the first night this bot survives evolution as one of the strongest, so the gate is judged only on trades it was never tuned on.</p>`;
  } else {
    gate = `<p class="muted">Judged on trades since ${esc(clock(g.since * 1000))}. ${g.eligible
      ? "Passed every check on trades it had never seen."
      : `${g.met} of ${g.total} checks met.`}</p>
      <ul class="checks" style="margin-top:10px">${g.checks.map((c) => {
        const [val, tgt] = fmtCheck(c);
        return `<li class="${c.ok ? "ok" : "no"}">${c.ok ? icon("check") : icon("dash")}<span>${esc(c.label)}</span><span><span class="val">${esc(val)}</span><span class="tgt">${esc(tgt)}</span></span></li>`;
      }).join("")}</ul>`;
  }
  const trades = (b.trades || []).length ? table("bot-trades", [
    { key: "opened", label: "Opened", render: (t) => esc(clock(t.opened)) },
    { key: "symbol", label: "Coin", cls: "primary", render: (t) => esc(t.symbol) },
    { key: "exit_reason", label: "Result", render: (t) => (t.closed ? `<span class="muted">${esc(t.exit_reason || STATUS_LABEL[t.status])}</span>` : tradeStatus(t)) },
    { key: "net_sol", label: "Net", num: true, render: (t) => `<span class="${tone(t.net_sol)}">${esc(sol(t.net_sol, { signed: true, unit: false }))}</span>` },
  ], b.trades, { sortable: false, compact: true, rowAttrs: (t) => `class="clickable" data-open="trade" data-id="${esc(t.position_id)}" tabindex="0"` })
    : emptyNote("No trades yet", b.state === "trading" ? "It enters when a coin matches its rules below." : b.state_label);
  const params = Object.entries(b.params || {}).map(([k, v]) => [human(k), esc(plainValue(v))]);
  const controls = `<div class="action-row">
      <button class="btn small" data-botctl="${esc(b.bot_id)}" data-pause="${b.paused ? "0" : "1"}">${icon(b.paused ? "play" : "pause")}${b.paused ? "Resume this bot" : "Pause this bot"}</button>
      <button class="btn small" data-analyze="${esc(b.bot_id)}">${icon("thinking")}${state.analyzing === b.bot_id ? "Analyzing" : "Analyze with AI"}</button></div>`;
  const lessons = (b.lessons || []).length
    ? `<ul class="lessons">${b.lessons.map((l) => `<li><time>${esc(clock(l.ts_ms))}</time>${esc(l.title)}</li>`).join("")}</ul>`
    : emptyNote("No lessons yet", "Every losing trade is compared with this bot's winners and the difference is written here.");
  const analysis = b.analysis ? markdown(b.analysis) : `<p class="muted">No analysis yet. "Analyze with AI" sends this bot's rules, trades and lessons to the smartest AI you have configured and saves its review here and in the shared memory notes.</p>`;
  return `${b.paused ? `<p class="warn" style="margin-bottom:10px">Paused from the app: no new entries.</p>` : ""}
    <div class="big-line ${tone(b.net_sol)}">${esc(sol(b.net_sol, { signed: true }))}</div>
    <p class="muted" style="margin-top:4px">${num(b.total_trades)} trade${b.total_trades === 1 ? "" : "s"} · ${esc(b.strategy)} · generation ${b.generation}${b.parents.length ? ` · bred from ${esc(b.parents.join(" and "))}` : ""}</p>
    <div class="why" style="margin-top:16px"><p>${esc(b.style || "No rule summary for this strategy.")}</p><p class="faint">${esc(b.state_label)}</p></div>
    ${controls}
    <h3 class="section-title">Out-of-sample gate</h3>${gate}
    <h3 class="section-title">What it learned</h3>${lessons}
    <h3 class="section-title">AI analysis</h3>${analysis}
    <h3 class="section-title">Recent trades</h3>${trades}
    <h3 class="section-title">Parameters</h3>${kv(params)}`;
}

async function tradeDetail(id) {
  const r = await call("trade", id);
  if (r.error) return emptyNote("Could not load this trade", r.error);
  const t = r.trade;
  $("#drawer-title").textContent = t.name ? `${t.symbol} · ${t.name}` : t.symbol;
  const headline = t.closed
    ? `<div class="big-line ${tone(t.net_sol)}">${esc(sol(t.net_sol, { signed: true }))}</div><p class="muted" style="margin-top:4px"><span class="${tone(t.roi)}">${esc(pct(t.roi))}</span> on ${esc(sol(t.spend_sol))} · held ${esc(dur(t.hold_s))}</p>`
    : `<div class="big-line">${esc(sol(t.spend_sol))}</div><p class="muted" style="margin-top:4px">${t.status === "AWAITING_PUMPSWAP" ? "Coin graduated to PumpSwap; selling there is not built yet, so it is held" : "Still open"} · held ${esc(dur(t.hold_s))}</p>`;
  const s = r.signal;
  const h = t.holders;
  const bought = [
    `<p>${esc(t.entry_reason || (s && s.reason) || "No reason was recorded for this entry.")}</p>`,
    isNum(t.entry_progress) ? `<p class="faint">Bought at ${pct(t.entry_progress, { signed: false })} of the bonding curve${s && isNum(s.p_rug) ? ` · estimated rug risk ${pct(s.p_rug * 100, { signed: false, digits: 0 })}` : ""}${s && isNum(s.score) ? ` · signal score ${num(s.score, 2)}` : ""}</p>` : "",
    h && isNum(h.sellers_pct) ? `<p class="faint">${pct(h.sellers_pct, { signed: false, digits: 0 })} of its ${num(h.traders)} wallets had sold before the bot bought.</p>` : "",
    h && isNum(h.radar_pct) ? `<p class="faint">The crash radar saw a ${pct(h.radar_pct, { signed: false, digits: 0 })} chance that one person crashes this coin${isNum(h.radar_top_pct) && h.radar_top_pct >= h.radar_pct + 5 ? ` (${pct(h.radar_top_pct, { signed: false, digits: 0 })} at its highest)` : ""}. Its warning alone doesn't stop a trade.</p>` : "",
    h && isNum(h.edge) ? `<p class="faint">${h.edge > 0 ? "The AI pilot wanted this coin at that moment." : "The AI pilot would not have bought it at that moment."}</p>` : "",
    h && isNum(h.wallets) ? `<p class="faint">${h.wallets ? `${num(h.wallets)} big ${h.wallets === 1 ? "wallet" : "wallets"} (1% or more) held ${pct(h.group_pct, { signed: false })} of the supply${isNum(h.group_drop_pct) ? ` · all selling at once would have dropped the price ${pct(h.group_drop_pct, { signed: false, digits: 0 })}` : ""}` : "No wallet held 1% of the supply or more"}</p>` : "",
  ].join("");
  const sold = t.closed
    ? `<p>${esc(t.exit_reason || "Closed")}</p>`
    : `<p class="muted">Not sold yet. The engine re-checks every exit rule on each trade in this coin.</p>`;
  const fills = (r.fills || []).length ? table("fills", [
    { key: "ts_ms", label: "Time", render: (f) => esc(clock(f.ts_ms, { seconds: true })) },
    { key: "side", label: "Side", render: (f) => esc(f.side === "BUY" ? "Buy" : "Sell") },
    { key: "sol", label: "SOL", num: true, render: (f) => esc(sol(f.sol, { unit: false })) },
    { key: "tokens", label: "Tokens", num: true, render: (f) => compact(f.tokens) },
    { key: "note", label: "Note", render: (f) => esc(f.reverted ? `Reverted${f.error ? `: ${f.error}` : ""}` : f.dropped ? "Dropped in transit" : f.sim_mode === "mainnet" ? "Mainnet simulation" : "Fork simulation") },
  ], r.fills, { sortable: false, compact: true }) : emptyNote("No fills", "This position has no recorded fills.");
  const costs = kv([
    ["pump.fun fees", esc(sol(t.curve_fees_sol))],
    ["Network fees", esc(sol(t.network_fees_sol))],
    ["Priority tips", esc(sol(t.tips_sol))],
    ["Landing delay", isNum(t.landing_ms) ? `${num(t.landing_ms)} ms` : DASH],
    ["Compute units", isNum(t.units) ? num(t.units) : DASH],
  ]);
  const a = r.audit;
  const audit = a ? kv([
    ["Top 10 holders", isNum(a.top10_holder_pct) ? pct(a.top10_holder_pct, { signed: false }) : DASH],
    ["Creator holds", isNum(a.dev_holder_pct) ? pct(a.dev_holder_pct, { signed: false }) : DASH],
    ["Bundled at launch", isNum(a.slot0_bundler_pct) ? pct(a.slot0_bundler_pct, { signed: false }) : DASH],
    ["Mint authority revoked", a.mint_auth_revoked == null ? DASH : a.mint_auth_revoked ? "Yes" : `<span class="neg">No</span>`],
    ["Risky token extensions", a.dangerous_extensions ? `<span class="neg">${esc(a.dangerous_extensions)}</span>` : "None"],
  ]) : emptyNote("Not audited", "This coin was traded before its on-chain audit finished.");
  const detail = s && s.detail && Object.keys(s.detail).length ? `<h3 class="section-title">Signal inputs</h3>${kv(Object.entries(s.detail).map(([k, v]) => [human(k), esc(plainValue(v))]))}` : "";
  return `${headline}
    <p class="muted" style="margin-top:2px">${esc(t.bot_id)} · ${esc(t.strategy)} · opened ${esc(clock(t.opened, { seconds: true }))}</p>
    <h3 class="section-title">Why it bought</h3><div class="why">${bought}</div>
    <h3 class="section-title">Why it sold</h3><div class="why">${sold}</div>
    <h3 class="section-title">Fills</h3>${fills}
    <h3 class="section-title">Costs</h3>${costs}
    <h3 class="section-title">Coin audit</h3>${audit}
    ${detail}
    ${linkRow(t.mint)}`;
}

function linkRow(mint) {
  if (String(mint).startsWith("recorded-")) return ""; // the demo plays recorded coins whose addresses were never stored
  return `<div class="link-row">
    <button class="btn small" data-link="pumpfun" data-mint="${esc(mint)}">${icon("external")}pump.fun</button>
    <button class="btn small" data-link="solscan" data-mint="${esc(mint)}">${icon("external")}Solscan</button>
    <button class="btn small" data-link="dexscreener" data-mint="${esc(mint)}">${icon("external")}DEX Screener</button></div>
    <p class="faint mono" style="margin-top:10px;word-break:break-all">${esc(mint)}</p>`;
}

function coinDetail(mint) {
  const c = ((state.cache.coins && state.cache.coins.coins) || []).find((x) => x.mint === mint);
  if (!c) return emptyNote("No longer watched", "This coin dropped out of the live table. Coins that go quiet are released to save credits.");
  $("#drawer-title").textContent = c.name ? `${c.symbol} · ${c.name}` : c.symbol;
  const p = (v) => (isNum(v) ? pct(v, { signed: false }) : DASH);
  return `<div class="big-line">${c.migrated ? "Graduated" : pct(c.progress, { signed: false })}</div>
    <p class="muted" style="margin-top:4px">${c.migrated ? "Moved to PumpSwap" : "of the bonding curve filled"} · market cap ${esc(sol(c.mcap_sol, { digits: 0 }))}</p>
    <h3 class="section-title">Flow</h3>${kv([
      ["Net buying, last 30s", `<span class="${tone(c.inflow_30s)}">${esc(sol(c.inflow_30s, { signed: true }))}</span>`],
      ["Unique buyers, last 60s", num(c.buyers_60s)],
      ["Trades seen", num(c.trades_seen)],
      ["Signer ratio", isNum(c.signer_ratio) ? num(c.signer_ratio, 2) : DASH],
      ["Trade-size concentration", isNum(c.gini) ? num(c.gini, 2) : DASH],
      ["Watched for", esc(dur(c.observed_s))],
    ])}
    <h3 class="section-title">Holders</h3>${kv([
      ["Top 10 holders", p(c.top10)],
      ["Creator holds", p(c.dev)],
      ["Bundled at launch", p(c.bundled)],
      ["On-chain audit", c.audited ? "Done" : "Pending"],
    ])}
    ${linkRow(c.mint)}`;
}

/* ------------------------------------------------------------------ compete */

async function refreshCompete() {
  if (state.competeDirty) return;  // never overwrite the start form while you fill it in
  const r = await call("arena");
  if (r.error) { $("#compete-meta").textContent = `Could not read the arena: ${r.error}`; return; }
  state.cache.compete = r;
  renderCompete();
}

function thoughtCard(t) {
  const orders = (t.orders || []).map((o) => o.type === "buy"
    ? `<li><strong>Buy</strong> ${esc(o.coin)} for ${esc(String(o.size_sol))} SOL, testing "${esc(o.method)}"${o.why ? `: ${esc(o.why)}` : ""}${o.exit_plan ? `<br><span class="faint">Exit plan: ${esc(o.exit_plan)}</span>` : ""}</li>`
    : o.type === "plan"
      ? `<li><strong>New exit plan</strong> for ${esc(o.coin)}: ${esc(o.exit_plan || "")}</li>`
      : `<li><strong>Sell</strong> ${Math.round((o.fraction || 1) * 100)}% of ${esc(o.coin)}${o.why ? `: ${esc(o.why)}` : ""}</li>`).join("");
  const refused = (t.refused || []).map((x) => `<li class="faint">Refused: ${esc(x)}</li>`).join("");
  const latency = (t.context && t.context.latency_ms ? ` · ${(t.context.latency_ms / 1000).toFixed(1)} s` : "") + (t.context && t.context.tokens ? ` · ${num(t.context.tokens)} tokens` : "");
  return `<article class="thought"><header><strong>${esc(t.bot_id)}</strong><span class="faint">${esc(clock(t.ts * 1000))} · ${esc(t.model || "")}${latency}</span></header>
    <div class="thought-text">${esc(t.thinking || "")}</div>${orders || refused ? `<ul class="thought-orders">${orders}${refused}</ul>` : `<div class="faint thought-none">No trade this time.</div>`}</article>`;
}

function thoughtFeed(r, bots) {
  const f = state.competeFilter || "all";
  const chips = ["all", ...bots].map((b) => `<button class="chip${f === b ? " on" : ""}" data-cfilter="${esc(b)}">${b === "all" ? "Everyone" : esc(b)}</button>`).join("");
  const items = (r.thoughts || []).filter((t) => f === "all" || t.bot_id === f).slice(0, 40);
  return `<div class="chips">${chips}</div>${items.length ? items.map(thoughtCard).join("") : emptyNote("No thinking yet", "Each competitor writes out its reasoning before every decision; it shows up here within a minute of the start.")}`;
}

function competeSummaryText(d) {
  if (!d || !(d.bots || []).length) return "no settings saved yet";
  const mins = Math.round((d.duration_h || 0.5) * 60);
  const length = mins >= 60 ? `${num(mins / 60, mins % 60 ? 1 : 0)} h` : `${mins} min`;
  return `${d.bots.join(", ")} · ${length} · ${num(d.stake_sol, 2)} SOL stake each · at most ${num(d.max_trade_sol, 2)} SOL a trade · ${d.deep === false ? "fast" : "deep"} thinking`;
}

function competeLive(r) {
  const st = r.status || {};
  const left = Math.max(0, (st.ends || 0) - Date.now() / 1000);
  const board = (st.leaderboard || []).map((x) => `<li><span class="faint">${x.rank}.</span> <strong>${esc(x.bot_id)}</strong> <span class="${x.score >= 0 ? "pos" : "neg"}">${x.score >= 0 ? "+" : ""}${num(x.score, 4)}</span><span class="faint"> · ${x.trades} trades${x.open ? `, ${x.open} open` : ""}${x.timeout_min ? `, timeout ${x.timeout_min} min` : ""}</span></li>`).join("");
  return `<div class="compete-banner" role="status">
    <div><div class="compete-banner-title"><span class="live-dot" aria-hidden="true"></span>Compete mode is on</div>
      <p>Match ${esc(st.match_id || "")} · ${esc(dur(left))} left · ${((st.config || {}).bots || []).length} AI traders race with no stop loss. Training and the helper bots are paused and every other bot sits out until it ends; then every model retrains.</p>
      <ol class="compete-mini">${board}</ol></div>
    <div class="compete-actions"><button class="btn small" data-goto="compete">Watch the match</button><button class="btn small" data-confirm-compete="stop">Stop match</button></div>
  </div>`;
}

function competeOff(r, where) {
  const d = r.defaults || {};
  if (where === "bots" && state.competeEditing) return competeForm(r);
  const why = !r.running ? "Start the bot first: matches run inside it." : !r.ai_ready ? "No AI provider is set up (Groq or Gemini keys in .env, or Ollama)." : "";
  const ready = !why && (d.bots || []).length >= 2;
  return `<div class="compete-off">
    <div><div class="compete-off-title">Compete mode is off</div>
      <p class="faint">Next match: ${esc(competeSummaryText(d))}</p>${why ? `<p class="warn-note">${esc(why)}</p>` : ""}</div>
    <div class="compete-actions"><button class="btn small primary" data-compete-quick="1"${ready ? "" : " disabled"}>Turn on</button><button class="btn small" data-compete-edit="1">Edit settings</button></div>
  </div>`;
}

function competeForm(r) {
  const d = r.defaults || {};
  const picks = state.competePicks || d.bots || [];
  const botRows = (r.bots || []).map((b) => `<label class="pick"><input type="checkbox" data-cpick="${esc(b.bot_id)}"${picks.includes(b.bot_id) ? " checked" : ""}><span>${esc(b.bot_id)}</span><span class="faint">last 24 h: ${b.trades} trades, ${b.won} won, ${b.net_sol >= 0 ? "+" : ""}${num(b.net_sol, 4)} SOL</span></label>`).join("");
  const length = String(d.duration_h ?? 0.5);
  const lengths = [["0.25", "15 minutes"], ["0.5", "30 minutes"], ["1", "1 hour"], ["2", "2 hours"], ["6", "6 hours"], ["24", "24 hours"]];
  if (!lengths.some(([v]) => v === length)) lengths.unshift([length, `${num(Number(length), 2)} h`]);
  return `<div class="compete-off compete-editing"><div class="compete-form">
    <div class="compete-off-title">Compete settings</div>
    <p class="faint">Pick 2 to 4 Final Stretch bots. In a match each is driven by an AI that may break its training rules, with no stop loss; helpers and training pause until it ends.</p>
    <div class="picks">${botRows || `<p class="faint">No Final Stretch bots found.</p>`}</div>
    <div class="compete-fields">
      <label>Length <select data-cfield="duration_h">${lengths.map(([v, l]) => `<option value="${v}"${v === length ? " selected" : ""}>${l}</option>`).join("")}</select></label>
      <label>Stake each (SOL) <input class="num-input" type="number" data-cfield="stake_sol" min="0.2" max="5" step="0.1" value="${esc(String(d.stake_sol ?? 0.5))}"></label>
      <label>Most per trade (SOL) <input class="num-input" type="number" data-cfield="max_trade_sol" min="0.08" max="0.25" step="0.01" value="${esc(String(d.max_trade_sol ?? 0.1))}"></label>
      <label>Think every (s) <input class="num-input" type="number" data-cfield="think_every_s" min="20" max="600" step="5" value="${esc(String(d.think_every_s ?? 45))}"></label>
      <label>Thinking <select data-cfield="deep"><option value="1"${d.deep === false ? "" : " selected"}>Deep (larger model)</option><option value="0"${d.deep === false ? " selected" : ""}>Fast (smaller model)</option></select></label>
    </div>
    <div class="settings-actions"><button class="btn primary" id="compete-start"${r.running ? "" : " disabled"}>Start match</button><button class="btn" id="compete-save">Save settings</button><button class="btn" id="compete-cancel">Cancel</button><span class="faint">A match starts once the picked bots have no open trade.</span></div>
  </div></div>`;
}

function competePanel(r, where) {
  if (!r) return "";
  return (r.status || {}).active ? competeLive(r) : competeOff(r, where);
}

function competeConfigFromForm() {
  const config = { bots: $$("[data-cpick]").filter((el) => el.checked).map((el) => el.dataset.cpick) };
  $$("[data-cfield]").forEach((el) => { config[el.dataset.cfield] = Number(el.value); });
  config.deep = config.deep === 1;
  return config;
}

function competeDone(r) {
  flash(r.message || r.error);
  if (r.ok === false || r.error) return;
  state.competeDirty = false; state.competeEditing = false; state.competePicks = null;
  state.last.compete = 0; state.last.bots = 0; state.last.overview = 0;
  if (r.defaults && state.cache.competeLight) state.cache.competeLight.defaults = r.defaults;
  if (state.view === "bots") renderBots();
}

function renderCompete() {
  const r = state.cache.compete;
  if (!r) return put($("#compete-body"), LOADING);
  const st = r.status || {};
  if (st.active) {
    const left = Math.max(0, st.ends - Date.now() / 1000);
    $("#compete-meta").textContent = `match ${st.match_id} · ${dur(left)} left`;
    const board = table("compete-board", [
      { key: "rank", label: "#", render: (x) => `<span class="faint">${x.rank}</span>` },
      { key: "bot_id", label: "Competitor", cls: "primary", render: (x) => `${esc(x.bot_id)}${x.thinking ? `<span class="sub">thinking now</span>` : x.timeout_min ? `<span class="sub neg">timeout ${x.timeout_min} min</span>` : ""}` },
      { key: "score", label: "Score", num: true, render: (x) => `<span class="${x.score >= 0 ? "pos" : "neg"}">${x.score >= 0 ? "+" : ""}${num(x.score, 4)}</span>` },
      { key: "net_sol", label: "Profit", num: true, render: (x) => esc(sol(x.net_sol, { unit: false })) },
      { key: "trades", label: "Trades", num: true, render: (x) => `${x.trades} <span class="faint">(${x.wins} won)</span>` },
      { key: "streak", label: "Streak", num: true, render: (x) => (x.streak > 0 ? `<span class="pos">${x.streak} wins</span>` : x.streak < 0 ? `<span class="neg">${-x.streak} losses</span>` : DASH) },
      { key: "rewards", label: "Rewards / penalties", num: true, render: (x) => `<span class="pos">+${num(x.rewards, 2)}</span> / <span class="neg">-${num(x.penalties, 2)}</span>` },
      { key: "stake_left", label: "Stake left", num: true, render: (x) => (x.stake_left == null ? DASH : esc(String(x.stake_left))) },
      { key: "busts", label: "Busts", num: true, render: (x) => (x.busts ? `<span class="neg">${x.busts}</span>` : "0") },
    ], st.leaderboard || [], { compact: true });
    const events = (st.events || []).slice(0, 25).map((e) => `<li><time>${esc(clock(e.ts * 1000))}</time> <strong>${esc(e.bot_id || "match")}</strong> <span class="${e.points > 0 ? "pos" : e.points < 0 ? "neg" : "faint"}">${e.points ? (e.points > 0 ? "+" : "") + num(e.points, 3) : ""}</span> ${esc(e.detail)}</li>`).join("");
    put($("#compete-body"), `<div class="note-row"><p class="muted">${(st.config.bots || []).length} competitors · ${esc(String(st.config.stake_sol))} SOL stake each · at most ${esc(String(st.config.max_trade_sol))} SOL a trade · each thinks every ${Math.round(st.config.think_every_s)} s (every 20 s while holding) · ${st.config.deep === false ? "fast" : "deep"} thinking · no stop loss</p>
      <button class="btn small" data-confirm-compete="stop">Stop match</button></div>
      <h2 class="section-title">Leaderboard</h2>${board}
      <div class="cols compete-cols"><div><h2 class="section-title">Their thinking</h2>${thoughtFeed(r, st.config.bots || [])}</div>
      <div><h2 class="section-title">Rewards, penalties and trades</h2>${events ? `<ol class="events">${events}</ol>` : emptyNote("Nothing yet", "Every closed trade, bonus and penalty shows up here.")}</div></div>`);
    return;
  }
  $("#compete-meta").textContent = r.running ? "no match running" : "start the bot to run a match";
  const last = (r.history || [])[0];
  const lastBlock = last ? `<h2 class="section-title">Last match (${esc(last.match_id)}, ${esc(last.status)})</h2>${table("compete-last", [
      { key: "bot_id", label: "Competitor", cls: "primary", render: (x) => `${esc(x.bot_id)}${last.winner === x.bot_id ? ` <span class="badge ok">Winner</span>` : ""}` },
      { key: "score", label: "Score", num: true, render: (x) => num(x.score, 4) },
      { key: "net_sol", label: "Profit", num: true, render: (x) => esc(sol(x.net_sol, { unit: false })) },
      { key: "trades", label: "Trades", num: true, render: (x) => `${x.trades} (${x.wins} won)` },
      { key: "busts", label: "Busts", num: true },
    ], last.ranking || [], { compact: true })}<h2 class="section-title">Their thinking</h2>${thoughtFeed(r, (last.config || {}).bots || [])}` : "";
  const methods = ((r.shared || {}).methods || []).map((m) => `<li><strong>${esc(m.name)}</strong> <span class="faint">(${esc(m.by)}, ${m.trades} trades, ${m.net_sol >= 0 ? "+" : ""}${num(m.net_sol, 4)} SOL)</span>${m.description ? `: ${esc(m.description)}` : ""}</li>`).join("");
  put($("#compete-body"), `${competeOff(r, "compete")}
    ${lastBlock}
    <h2 class="section-title">Shared memory: proven methods</h2>${methods ? `<ul class="methods">${methods}</ul>` : emptyNote("Nothing proven yet", `A method lands here only after it made money over several trades in a match.`)}`);
}

/* ------------------------------------------------------------------ settings */

const SETTING_GROUPS = [
  ["After a losing streak", ["cooloff_enabled", "cooloff_after_losses", "cooloff_minutes"]],
  ["Long runs", ["whole_market", "stay_awake"]],
  ["Limits", ["daily_loss_limit_enabled", "daily_loss_limit_sol", "max_open_per_bot", "max_bots_per_coin"]],
  ["Rug guard", ["fake_crowd_guard", "crash_crew_guard", "radar_learns", "max_holder_pct", "max_group_drop_pct", "act_on_tested_sales", "skip_worst_devs"]],
  ["Team rules", ["prove_first", "one_bot_per_signal", "stars_first", "bench_enabled"]],
  ["Features on trial", ["market_brake_enabled", "quiet_hours_enabled", "post_grad_hold_enabled", "overrides_enabled"]],
];

async function refreshSettings() {
  if (state.settingsDirty) return;  // never overwrite what you are editing
  const [r, periods] = await Promise.all([call("quick_settings"), call("overview_periods")]);
  if (r.error) { $("#settings-meta").textContent = `Could not read settings: ${r.error}`; return; }
  state.cache.settings = r;
  if (!periods.error) state.cache.periods = periods;
  renderSettings();
}

function overviewPeriods(p) {
  if (!p) return "";
  const when = (ms) => new Date(ms).toLocaleString("en-US", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
  const now = p.since_ms ? `The Overview counts trades closed since ${esc(when(p.since_ms))}.` : "The Overview counts every trade since the start.";
  const rows = (p.history || []).map((h) => `<tr><td>${esc(when(h.from_ms))} to ${esc(when(h.to_ms))}${h.auto ? ' <span class="faint">(daily rule)</span>' : ""}</td><td class="num"><span class="${tone(h.total_sol)}">${esc(sol(h.total_sol, { signed: true }))}</span></td><td class="num">${num(h.closed_trades || 0)}</td><td class="num">${h.win_rate == null ? DASH : pct(h.win_rate * 100, { signed: false, digits: 0 })}</td></tr>`).join("");
  return `<h2 class="section-title">Overview</h2><div class="settings-group"><div class="setting-row"><div class="setting-text">
    <div class="setting-label">Clear the overview</div>
    <div class="setting-help">${now} Every 24 hours the Overview clears itself if it is down any SOL; when it is up it keeps counting. Clearing starts the Overview's profit, chart, win rate and leading bots from zero. Nothing is deleted: the period so far is saved below, Revert brings it back, and trades, bots, training and the paper wallet are untouched.</div></div>
    <div class="setting-control settings-buttons"><button class="btn" data-ov-clear="1">Clear the overview</button><button class="btn" data-ov-revert="1"${(p.history || []).length ? "" : " disabled"}>Revert last clear</button></div></div>
    ${rows ? `<div class="table-wrap"><table class="periods"><thead><tr><th>Saved period</th><th class="num">Profit</th><th class="num">Trades</th><th class="num">Win rate</th></tr></thead><tbody>${rows}</tbody></table></div>` : ""}</div>`;
}

function settingControl(s) {
  const id = `qs-${s.key}`;
  if (s.kind === "bool") {
    return `<label class="switch" for="${id}"><input type="checkbox" id="${id}" data-qs="${esc(s.key)}"${s.value ? " checked" : ""}><span class="track"></span><span class="state">${s.value ? "On" : "Off"}</span></label>`;
  }
  const step = s.kind === "int" ? "1" : "0.01";
  return `<input class="num-input" type="number" id="${id}" data-qs="${esc(s.key)}" min="${s.min}" max="${s.max}" step="${step}" value="${esc(String(s.value))}"><span class="range faint">${esc(String(s.min))}-${esc(String(s.max))}</span>`;
}

function renderSettings() {
  const r = state.cache.settings;
  if (!r) return put($("#settings-body"), LOADING);
  const byKey = Object.fromEntries((r.settings || []).map((s) => [s.key, s]));
  $("#settings-meta").textContent = r.running ? "the running bot reads these within seconds" : "saved settings apply when the bot starts";
  const groups = SETTING_GROUPS.map(([title, keys]) => `<h2 class="section-title">${esc(title)}</h2><div class="settings-group">${keys.filter((k) => byKey[k]).map((k) => {
    const s = byKey[k];
    const changed = s.value !== s.default ? `<span class="badge wait" title="Default: ${esc(String(s.default))}">Changed</span>` : "";
    return `<div class="setting-row"><div class="setting-text"><div class="setting-label">${esc(s.label)} ${changed}</div><div class="setting-help">${esc(s.help)}</div></div><div class="setting-control">${settingControl(s)}</div></div>`;
  }).join("")}</div>`).join("");
  put($("#settings-body"), `${overviewPeriods(state.cache.periods)}${groups}<div class="settings-actions"><button class="btn primary" id="settings-save">Save settings</button><button class="btn" id="settings-defaults">Back to defaults</button><span class="faint" id="settings-dirty"></span></div>`);
}

function collectSettings() {
  const values = {};
  $$("[data-qs]").forEach((el) => { values[el.dataset.qs] = el.type === "checkbox" ? el.checked : Number(el.value); });
  return values;
}

document.addEventListener("input", (ev) => {
  const pick = ev.target.closest && ev.target.closest("[data-cpick], [data-cfield]");
  if (pick) {
    state.competeDirty = true;
    state.competePicks = $$("[data-cpick]").filter((x) => x.checked).map((x) => x.dataset.cpick);
    const boxes = $$("[data-cpick]");
    if (state.competePicks.length > 4 && pick.dataset.cpick) { pick.checked = false; state.competePicks = state.competePicks.filter((b) => b !== pick.dataset.cpick); flash("At most 4 competitors."); }
    return;
  }
  const el = ev.target.closest && ev.target.closest("[data-qs]");
  if (!el) return;
  state.settingsDirty = true;
  if (el.type === "checkbox") { const st = el.parentElement.querySelector(".state"); if (st) st.textContent = el.checked ? "On" : "Off"; }
  const note = $("#settings-dirty");
  if (note) note.textContent = "Unsaved changes";
});

/* ------------------------------------------------------------------ routing & loop */

const REFRESH = { compete: refreshCompete, overview: refreshOverview, thinking: refreshThinking, team: refreshTeam, training: refreshTraining, wallet: refreshWallet, terminal: refreshTerminal, bots: refreshBots, trades: refreshTrades, coins: refreshCoins, radar: refreshRadar, health: refreshHealth, costs: refreshCosts, settings: refreshSettings };
const RENDER = { compete: renderCompete, overview: renderOverview, thinking: renderThinking, team: renderTeam, training: renderTraining, wallet: renderWallet, terminal: renderTerminal, bots: renderBots, trades: renderTrades, coins: renderCoins, radar: renderRadar, health: renderHealth, costs: renderCosts, settings: renderSettings };
const EVERY = { compete: 3000, overview: 3000, thinking: 3000, team: 4000, training: 2000, wallet: 2000, terminal: 1000, bots: 4000, trades: 3000, coins: 2500, radar: 2000, health: 3000, costs: 10000, settings: 15000 };

function showView(view) {
  if (!REFRESH[view]) view = "overview";
  if (state.view !== view) closeDrawer();
  state.view = view;
  $$(".view").forEach((s) => { s.hidden = s.dataset.view !== view; });
  $$(".nav a").forEach((a) => { if (a.dataset.view === view) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  if (RENDER[view]) RENDER[view]();
  state.last[view] = Date.now();
  REFRESH[view]().then(markActiveRows);
}

async function tick() {
  try {
    if (!document.hidden) {
      const now = Date.now();
      if (now - (state.last.status || 0) >= 2000) { state.last.status = now; await refreshStatus(); }
      if (now - (state.last[state.view] || 0) >= EVERY[state.view]) { state.last[state.view] = now; await REFRESH[state.view](); markActiveRows(); }
      if (state.drawer && now - (state.last.drawer || 0) >= 5000) { state.last.drawer = now; await refreshDrawer(); }
    }
  } finally {
    setTimeout(tick, 500);
  }
}

document.addEventListener("click", (ev) => {
  const target = ev.target.closest("button, [data-open], [data-jump], a");
  if (!target) return;
  if (target.dataset.control) return void control(target.dataset.control);
  if (target.dataset.ovRevert) return void call("overview_revert").then((r) => { flash(r.message || r.error); state.last.settings = 0; state.last.overview = 0; if (state.view === "overview") refreshOverview(); else refreshSettings(); });
  if (target.dataset.scroll) { ev.preventDefault(); const el = document.getElementById(target.dataset.scroll); if (el) el.scrollIntoView({ behavior: "smooth", block: "start" }); return; }
  if (target.dataset.jump) { const card = document.getElementById(`bot-card-${target.dataset.jump}`); if (card) card.scrollIntoView({ behavior: "smooth", block: "center" }); return; }
  if (target.dataset.ovClear) {
    if (target.dataset.armed === "1") return void call("overview_clear").then((r) => { flash(r.message || r.error); state.last.settings = 0; state.last.overview = 0; if (state.view === "overview") refreshOverview(); else refreshSettings(); });
    target.dataset.armed = "1";
    target.textContent = "Click again to clear";
    target.classList.add("danger-confirm");
    return void setTimeout(() => { target.dataset.armed = ""; target.classList.remove("danger-confirm"); target.textContent = target.dataset.label || "Clear the overview"; }, 5000);
  }
  if (target.id === "compete-start") return void call("arena_start", competeConfigFromForm()).then(competeDone);
  if (target.id === "compete-save") return void call("set_arena_defaults", competeConfigFromForm()).then(competeDone);
  if (target.id === "compete-cancel") { state.competeDirty = false; state.competeEditing = false; state.competePicks = null; return void renderBots(); }
  if (target.dataset.competeEdit) { state.competeEditing = true; state.competeDirty = false; if (state.view !== "bots") return void showView("bots"); return void renderBots(); }
  if (target.dataset.goto) return void showView(target.dataset.goto);
  if (target.dataset.competeQuick) {
    const d = (state.cache.competeLight || state.cache.compete || {}).defaults;
    if (!d) return;
    if (target.dataset.armed === "1") { target.disabled = true; return void call("arena_start", d).then(competeDone); }
    target.dataset.armed = "1";
    target.textContent = "Click again to start";
    target.classList.add("danger-confirm");
    return void setTimeout(() => { target.dataset.armed = ""; target.classList.remove("danger-confirm"); target.textContent = "Turn on"; }, 5000);
  }
  if (target.dataset.cfilter) { state.competeFilter = target.dataset.cfilter; return void renderCompete(); }
  if (target.dataset.confirmCompete) {
    if (target.dataset.armed === "1") return void call("arena_stop").then((r) => flash(r.message || r.error));
    target.dataset.armed = "1";
    target.textContent = "Click again to stop the match";
    target.classList.add("danger-confirm");
    return void setTimeout(() => { target.dataset.armed = ""; target.classList.remove("danger-confirm"); target.textContent = "Stop match"; }, 5000);
  }
  if (target.id === "settings-save") {
    return void call("set_quick_settings", collectSettings()).then((r) => {
      flash(r.message || r.error);
      if (r.ok) { state.settingsDirty = false; state.cache.settings = null; refreshSettings(); }
    });
  }
  if (target.id === "settings-defaults") {
    const r = state.cache.settings;
    (r && r.settings || []).forEach((s) => {
      const el = $(`#qs-${s.key}`);
      if (!el) return;
      if (el.type === "checkbox") { el.checked = !!s.default; const st = el.parentElement.querySelector(".state"); if (st) st.textContent = s.default ? "On" : "Off"; }
      else el.value = String(s.default);
    });
    state.settingsDirty = true;
    const note = $("#settings-dirty");
    if (note) note.textContent = "Defaults filled in: press Save to apply";
    return;
  }
  if (target.id === "export-thinking") return void exportThinking();
  if (target.dataset.term) { state.term.filter = target.dataset.term; return void renderTerminal(); }
  if (target.dataset.action) return void call("action", target.dataset.action).then((r) => flash(r.message || r.error));
  if (target.dataset.confirm) {
    if (target.dataset.armed === "1") {
      target.dataset.armed = "";
      target.classList.remove("danger-confirm");
      target.textContent = target.dataset.original || target.textContent;
      return void call("action", target.dataset.confirm).then((r) => flash(r.message || r.error));
    }
    target.dataset.armed = "1";
    target.dataset.original = target.textContent;
    target.textContent = target.dataset.confirmLabel || "Click again to confirm";
    target.classList.add("danger-confirm");
    return void setTimeout(() => { if (target.dataset.armed === "1") { target.dataset.armed = ""; target.classList.remove("danger-confirm"); target.textContent = target.dataset.original; } }, 5000);
  }
  if (target.dataset.botctl) {
    return void call("bot_control", target.dataset.botctl, target.dataset.pause === "1").then((r) => { flash(r.message || r.error); state.last.drawer = 0; refreshDrawer(); });
  }
  if (target.dataset.analyze) {
    state.analyzing = target.dataset.analyze;
    refreshDrawer();
    flash("Asking the AI to review this bot. This can take up to a minute.");
    return void call("analyze_bot", target.dataset.analyze).then((r) => { state.analyzing = null; flash(r.error ? `Analysis failed: ${r.error}` : `Analysis by ${r.model} saved.`); refreshDrawer(); });
  }
  if (target.dataset.tfilter) {
    state.thinkFilter = target.dataset.tfilter;
    state.cache.thinking = null;
    renderThinking();
    return void refreshThinking();
  }
  if (target.dataset.range) {
    state.range = target.dataset.range; save("range", state.range);
    return void renderOverview();
  }
  if (target.dataset.filter) {
    state.tradeFilter = target.dataset.filter;
    state.cache.trades = null;
    renderTrades();
    return void refreshTrades();
  }
  if (target.dataset.radar) {
    state.radarOrder = target.dataset.radar;
    state.sorts.radar = null;
    return void renderRadar();
  }
  if (target.classList.contains("th-sort")) {
    const key = target.dataset.table;
    const col = target.dataset.sort;
    const cur = state.sorts[key];
    state.sorts[key] = { key: col, dir: cur && cur.key === col && cur.dir === "desc" ? "asc" : "desc" };
    return void (RENDER[state.view] && RENDER[state.view]());
  }
  if (target.dataset.link) return void call("open_link", target.dataset.link, target.dataset.mint);
  if (target.dataset.folder) return void call("open_folder", target.dataset.folder);
  if (target.id === "drawer-close") return void closeDrawer();
  if (target.dataset.open) {
    if (state.drawer && state.drawer.kind === target.dataset.open && state.drawer.id === target.dataset.id && target.closest(".drawer") === null) return void closeDrawer();
    return void openDrawer(target.dataset.open, target.dataset.id);
  }
});

document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape") return closeDrawer();
  if ((ev.key === "Enter" || ev.key === " ") && ev.target.dataset && ev.target.dataset.open) {
    ev.preventDefault();
    openDrawer(ev.target.dataset.open, ev.target.dataset.id);
  }
});

window.addEventListener("hashchange", () => showView(location.hash.slice(1)));

function bindChart() {
  const el = $("#ov-chart");
  el.addEventListener("mousemove", (ev) => {
    if (!state.chart) return;
    const rect = el.getBoundingClientRect();
    state.hoverX = ev.clientX - rect.left;
    hoverChart(state.hoverX);
  });
  el.addEventListener("mouseleave", endHover);
  new ResizeObserver(() => { el._html = null; drawChart(); }).observe(el);
}

function bindTerminal() {
  const el = $("#term");
  el.addEventListener("scroll", () => { state.term.stick = el.scrollHeight - el.scrollTop - el.clientHeight < 40; });
}

function bindTooltip() {
  const tip = $("#tooltip");
  document.addEventListener("mousemove", (ev) => {
    const t = ev.target.closest && ev.target.closest("[data-tip]");
    if (!t) { tip.hidden = true; return; }
    tip.textContent = t.getAttribute("data-tip");
    tip.hidden = false;
    tip.style.left = `${ev.clientX + 12}px`;
    tip.style.top = `${ev.clientY - 30}px`;
  });
}

bindChart();
bindTooltip();
bindTerminal();
bindChat();
showView(location.hash.slice(1) || "overview");
tick();
