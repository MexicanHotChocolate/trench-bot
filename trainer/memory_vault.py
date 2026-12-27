"""The shared memory, written as plain Markdown notes in memory/ (open the folder as an Obsidian vault if you like).

The bots already share one memory in the database: every bot of a strategy trains on the same entry model,
reads the same lessons, wallet reputations, rug outcomes and hype scores. This folder is that memory in a
form people and AI models can read: one note per bot, the lessons, the models, the tracked wallets and a
daily journal, cross-linked with [[wiki links]]. The trainer rewrites it every 15 minutes; notes you add
yourself in memory/Notes/ are never touched.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import aiosqlite
import orjson

from config import DATA_DIR, PROJECT_ROOT
from db.filters import not_arena
from trainer.learning import MODEL_DIR

VAULT = PROJECT_ROOT / "memory"
ANALYSIS_DIR = DATA_DIR / "analysis"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _sol(lamports: Any) -> str:
    return f"{(int(lamports or 0)) / 1e9:+.4f} SOL"


async def _rows(conn: aiosqlite.Connection, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    async with conn.execute(sql, params) as cur:
        return list(await cur.fetchall())


STRATEGY_LABELS = {"final_stretch": "Final stretch", "wallet_convergence": "Wallet convergence", "second_leg": "Second leg", "cex_momentum": "CEX momentum",
                   "social_scout": "Social scout", "launch_ride": "Launch ride", "pilot": "AI pilot"}


def describe_rules(strategy: str, p: dict[str, Any]) -> str:
    """One line a person can read: what the bot buys and when it sells."""
    try:
        if strategy == "final_stretch":
            extra = []
            if float(p.get("max_p_dump", 1.0)) < 1.0:
                extra.append(f"dump risk under {float(p['max_p_dump']):.2f}")
            if float(p.get("max_net_inflow_30s_sol", 40)) < 40:
                extra.append(f"no spikes over {float(p['max_net_inflow_30s_sol']):.0f} SOL/30 s")
            if not p.get("fresh_creator_ok", True):
                extra.append("skips brand-new creators")
            if int(p.get("override_min_signs", 0) or 0) > 0:
                extra.append(f"may bend one rule on {int(p['override_min_signs'])} strong signs")
            initials = float(p.get("tp_initials_at_pct", 0.0) or 0.0)
            if float(p.get("min_market_roi", -100.0)) > -100.0:
                extra.append(f"sits out cold markets (below {float(p['min_market_roi']):+.0f}%)")
            if int(p.get("quiet_hours", 0) or 0) > 0:
                start = int(p.get("quiet_utc_from", 7))
                extra.append(f"no new trades {start:02d}-{(start + int(p['quiet_hours'])) % 24:02d} UTC")
            if int(p.get("post_grad_hold_s", 0) or 0) > 0:
                extra.append(f"rides {int(p['post_grad_hold_s']) // 60} min past graduation")
            return (f"buys at {float(p['entry_progress_min']):.0f}-{float(p['entry_progress_max']):.0f}% of the curve with {float(p['min_net_inflow_30s_sol']):.1f}+ SOL "
                    f"net buying{', ' + ', '.join(extra) if extra else ''}; "
                    f"{f'takes the stake back at +{initials:.0f}%, ' if initials > 0 else ''}panic-sells on a single {float(p['reflex_sell_pct_supply']):.1f}% sell, "
                    f"stop {float(p['stop_loss_pct']):.0f}%, sells stalled coins after {int(p['stagnation_s'])} s")
        if strategy == "wallet_convergence":
            return (f"buys when {int(p['min_wallets'])}+ tracked smart wallets buy within {int(p['window_s'])} s and the chart agrees; "
                    f"take profit +{float(p['tp1_pct']):.0f}%, stop {float(p['stop_loss_pct']):.0f}%")
        if strategy == "launch_ride":
            who = f" and whose amount paid in {int(p['min_operator_rides'])}+ earlier launches" if int(p.get("min_operator_rides", 0) or 0) > 0 else ""
            return (f"buys within {float(p['max_launch_age_s']):.0f} s of a launch whose creator bought {float(p['min_creator_buy_sol']):.0f}+ SOL in it{who}, "
                    f"sells {int(p['hold_s'])} s later, before the crew behind it does")
        if strategy == "pilot":
            extra = float(p.get("extra_edge", 0) or 0)
            return f"the AI decides: buys when it says that buying right now pays{f' by {extra:g} more than needed' if extra else ''}, sells {int(p['hold_s'])} s later"
        if strategy == "social_scout":
            return (f"buys coins posted {int(p['min_mentions'])}+ times on Telegram / DEX Screener at {float(p['entry_progress_min']):.0f}-"
                    f"{float(p['entry_progress_max']):.0f}% of the curve when buying is real and hype is {float(p['min_hype']):.0f}+")
    except (KeyError, TypeError, ValueError):
        pass
    return "cannot trade yet (strategy not built)"


async def write_survey(conn: aiosqlite.Connection) -> list[dict[str, Any]]:
    """memory/Survey.md: every bot at a glance, written in plain language. Returns the rows (the app and reports reuse them)."""
    from trainer.paper_ledger import read_paper_ledger

    now = time.time()
    ledger = read_paper_ledger()
    round_since = int(ledger["wallet"].get("since_ms", 0))
    day_since = int((now - 86_400) * 1000)
    bots = await _rows(conn, "SELECT bot_id, strategy_type, params_json FROM bot_genomes WHERE is_alive = 1 ORDER BY bot_id")
    trades = await _rows(conn, "SELECT bot_id, closed_ts_ms, net_realized_pnl_lamports, exit_reason FROM positions_ledger WHERE closed_ts_ms IS NOT NULL "
                               "AND status != 'REVERTED_ENTRY'")
    changes = {b: (ts, ev) for b, ts, ev in await _rows(conn, "SELECT bot_id, MAX(ts_ms), evidence_json FROM rule_changes GROUP BY bot_id")}
    out = []
    for bot_id, strategy, params_json in bots:
        params = orjson.loads(params_json)
        mine = [t for t in trades if t[0] == bot_id]
        rnd = [t for t in mine if int(t[1]) >= round_since]
        day = [t for t in mine if int(t[1]) >= day_since]
        net = lambda rows: sum(int(r[2] or 0) for r in rows) / 1e9  # noqa: E731
        wins = lambda rows: sum(1 for r in rows if int(r[2] or 0) > 0)  # noqa: E731
        entry = ledger["bots"].get(bot_id) or {}
        built = strategy in ("final_stretch", "wallet_convergence", "social_scout", "launch_ride", "pilot")
        if not built:
            verdict = "not built"
        elif entry.get("training"):
            verdict = "training"
        elif entry.get("benched"):
            verdict = "sitting out (rules lose on the newest coins)"
        elif not day:
            verdict = "idle (no trade in 24 h)"
        elif len(rnd) >= 5 and net(rnd) > 0:
            verdict = "promising"
        elif len(rnd) >= 5 and net(rnd) < -0.1:
            verdict = "struggling"
        else:
            verdict = "watch"
        change = changes.get(bot_id)
        out.append({"bot_id": bot_id, "strategy": STRATEGY_LABELS.get(strategy, strategy), "rules": describe_rules(strategy, params), "verdict": verdict,
                    "all_trades": len(mine), "all_net": round(net(mine), 4), "round_trades": len(rnd), "round_won": wins(rnd), "round_net": round(net(rnd), 4),
                    "day_trades": len(day), "day_net": round(net(day), 4), "trainings": int(entry.get("trainings", entry.get("resets", 0)) or 0),
                    "last_change": time.strftime("%m-%d %H:%M", time.localtime(change[0] / 1000)) if change else "",
                    "last_trade": time.strftime("%m-%d %H:%M", time.localtime(max(int(t[1]) for t in mine) / 1000)) if mine else ""})
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(now))
    lines = ["# Bot survey", "", f"Updated {stamp}. Wallet round {ledger['wallet'].get('epoch', 1)}: results below count paper trades after every fee.", "",
             "| Bot | Strategy | Verdict | This round | Last 24 h | All time | Trainings | Rules changed | Last trade |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        lines.append(f"| [[{r['bot_id']}]] | {r['strategy']} | {r['verdict']} | {r['round_trades']} trades, {r['round_won']} won, {r['round_net']:+.4f} | "
                     f"{r['day_trades']} trades, {r['day_net']:+.4f} | {r['all_trades']} trades, {r['all_net']:+.4f} | {r['trainings']} | "
                     f"{r['last_change'] or 'never'} | {r['last_trade'] or 'never'} |")
    lines += ["", "## What each bot does", ""] + [f"- **{r['bot_id']}** ({r['strategy']}): {r['rules']}" for r in out]
    lines += _override_lines(await override_trades(conn))
    lines += await _trial_lines(conn)
    _write(VAULT / "Survey.md", "\n".join(lines) + "\n")
    return out


async def _trial_lines(conn: aiosqlite.Connection) -> list[str]:
    """The post-graduation hold and the cold market brake, judged on live paper trades since each trial began."""
    def row(label: str, rows: list[tuple[Any, ...]]) -> str:
        nets = [int(r[0] or 0) / 1e9 for r in rows]
        if not nets:
            return f"| {label} | 0 | 0 | | |"
        return f"| {label} | {len(nets)} | {sum(1 for x in nets if x > 0)} | {sum(nets):+.4f} | {sum(nets) / len(nets) * 1000:+.2f} |"

    lines = ["", "## Trials", "", "Each trial runs on some Final Stretch bots while the rest keep the old behaviour. mSOL = thousandths of a SOL per trade."]
    hold_since = await _rows(conn, "SELECT value FROM kv_state WHERE key = 'post_grad_hold_v1'")
    if hold_since:
        since = int(float(hold_since[0][0]) * 1000)
        held = await _rows(conn, "SELECT net_realized_pnl_lamports FROM positions_ledger WHERE closed_ts_ms >= ? AND exit_reason = 'migrated_hold'", (since,))
        at_once = await _rows(conn, "SELECT net_realized_pnl_lamports FROM positions_ledger WHERE closed_ts_ms >= ? AND exit_reason = 'migrated' "
                                    "AND strategy_type = 'final_stretch'", (since,))
        lines += ["", f"**Holding 3 minutes past graduation** (since {time.strftime('%m-%d %H:%M', time.localtime(since / 1000))}): trades that "
                  "reached graduation, sold after the hold vs at once.", "", "| Exit | Trades | Won | Net SOL | Avg mSOL |", "|---|---|---|---|---|",
                  row("held 3 min, then sold", held), row("sold at once", at_once)]
    hold_trial = await _rows(conn, "SELECT value FROM kv_state WHERE key = 'hold_trial_v1'")
    if hold_trial:
        since = int(float(hold_trial[0][0]) * 1000)
        holders = {b for b, pj in await _rows(conn, "SELECT bot_id, params_json FROM bot_genomes WHERE is_alive = 1 AND strategy_type = 'final_stretch'")
                   if float(orjson.loads(pj).get("stop_loss_pct", 18.0)) >= 50.0 and float(orjson.loads(pj).get("reflex_sell_pct_supply", 2.0)) >= 10.0
                   and not float(orjson.loads(pj).get("take_profit_pct", 0.0) or 0.0)}
        trades = await _rows(conn, "SELECT net_realized_pnl_lamports, bot_id FROM positions_ledger WHERE closed_ts_ms >= ? AND status != 'REVERTED_ENTRY' "
                                   f"AND strategy_type = 'final_stretch' AND {not_arena()}", (since,))
        lines += ["", f"**Hold for graduation** (since {time.strftime('%m-%d %H:%M', time.localtime(since / 1000))}): bots holding for graduation "
                  f"(a -60% catastrophe stop, no panic sells; now {', '.join(sorted(holders)) or 'none'}) against every other Final Stretch bot.", "",
                  "| Group | Trades | Won | Net SOL | Avg mSOL |", "|---|---|---|---|---|",
                  row("holding for graduation", [t for t in trades if t[1] in holders]), row("the other exits", [t for t in trades if t[1] not in holders])]
    b_trial = await _rows(conn, "SELECT value FROM kv_state WHERE key = 'strategy_b_trial_v1'")
    if b_trial:
        since = int(float(b_trial[0][0]) * 1000)
        takers = {b for b, pj in await _rows(conn, "SELECT bot_id, params_json FROM bot_genomes WHERE is_alive = 1 AND strategy_type = 'final_stretch'")
                  if float(orjson.loads(pj).get("take_profit_pct", 0.0) or 0.0) > 0}
        trades = await _rows(conn, "SELECT net_realized_pnl_lamports, bot_id FROM positions_ledger WHERE closed_ts_ms >= ? AND status != 'REVERTED_ENTRY' "
                                   f"AND strategy_type = 'final_stretch' AND {not_arena()}", (since,))
        lines += ["", f"**Strategy B: early entry, very low dump risk, take profit** (since {time.strftime('%m-%d %H:%M', time.localtime(since / 1000))}): "
                  f"bots with a take-profit target ({', '.join(sorted(takers)) or 'none'}) against every other Final Stretch bot. Win rate = Won / Trades.", "",
                  "| Group | Trades | Won | Net SOL | Avg mSOL |", "|---|---|---|---|---|",
                  row("take-profit strategy (B)", [t for t in trades if t[1] in takers]), row("every other bot", [t for t in trades if t[1] not in takers])]
    brake_since = await _rows(conn, "SELECT value FROM kv_state WHERE key = 'market_brake_v1'")
    if brake_since:
        since = int(float(brake_since[0][0]) * 1000)
        braked = {b for b, pj in await _rows(conn, "SELECT bot_id, params_json FROM bot_genomes WHERE is_alive = 1 AND strategy_type = 'final_stretch'")
                  if float(orjson.loads(pj).get("min_market_roi", -100.0)) > -100.0}
        trades = await _rows(conn, "SELECT net_realized_pnl_lamports, bot_id, mint_or_symbol, entry_signal_ts_ms FROM positions_ledger WHERE closed_ts_ms >= ? "
                                   "AND status != 'REVERTED_ENTRY' AND strategy_type = 'final_stretch'", (since,))
        readings: dict[tuple[str, int], Any] = {}
        for mint, ts, features in await _rows(conn, "SELECT mint, ts_ms, features_json FROM signals WHERE ts_ms >= ? AND strategy_type = 'final_stretch'", (since,)):
            readings[(str(mint), int(ts))] = (orjson.loads(features or "{}").get("detail") or {}).get("mkt")

        def reading_of(t: tuple[Any, ...]) -> float | None:
            value = readings.get((str(t[2]), int(t[3])))
            return float(value) if isinstance(value, (int, float)) else None

        cold = [t for t in trades if (reading_of(t) is not None and reading_of(t) < -5.0)]
        other = [t for t in trades if (reading_of(t) is not None and reading_of(t) >= -5.0)]
        none = [t for t in trades if reading_of(t) is None]
        lines += ["", f"**Cold market brake** (since {time.strftime('%m-%d %H:%M', time.localtime(since / 1000))}): bots with the brake "
                  f"({', '.join(sorted(braked)) or 'none'}) sit out while the coins of the last 2 hours averaged below -5%.", "",
                  "| Group | Trades | Won | Net SOL | Avg mSOL |", "|---|---|---|---|---|",
                  row("bots with the brake", [t for t in trades if t[1] in braked]), row("bots without it", [t for t in trades if t[1] not in braked]),
                  row("every trade entered in a cold market", cold), row("every trade entered in a normal or warm market", other),
                  row("no market reading at entry", none)]
    return lines


async def override_trades(conn: aiosqlite.Connection) -> list[dict[str, Any]]:
    """Trades where a bot bent one rule on strong signs (the signal records "ovr:<rule>" for that bot), with their results."""
    bent: dict[tuple[str, str, int], str] = {}
    for mint, ts, features in await _rows(conn, "SELECT mint, ts_ms, features_json FROM signals WHERE features_json LIKE '%\"ovr:%'"):
        for b in (orjson.loads(features or "{}").get("bots") or []):
            if len(b) > 3 and str(b[3]).startswith("ovr:"):
                bent[(str(b[0]), str(mint), int(ts))] = str(b[3])[4:]
    if not bent:
        return []
    rows = await _rows(conn, "SELECT bot_id, mint_or_symbol, entry_signal_ts_ms, closed_ts_ms, net_realized_pnl_lamports, exit_reason FROM positions_ledger "
                             "WHERE status != 'REVERTED_ENTRY' AND entry_signal_ts_ms >= ?", (min(k[2] for k in bent),))
    out = []
    for bot_id, mint, ts, closed, net, reason in rows:
        rule = bent.get((str(bot_id), str(mint), int(ts)))
        if rule:
            out.append({"bot_id": bot_id, "mint": mint, "ts_ms": int(ts), "rule": rule, "closed": closed is not None,
                        "net": int(net or 0) / 1e9 if closed is not None else None, "exit": reason or ""})
    return sorted(out, key=lambda r: r["ts_ms"])


def _override_lines(trades: list[dict[str, Any]]) -> list[str]:
    closed = [t for t in trades if t["closed"]]
    lines = ["", "## Overrides", "", "A bot may bend one \"at least\" rule when the coin shows enough strong signs and very low dump risk, buying smaller. "
             "These are those trades, so we can see whether bending pays."]
    if not trades:
        return lines + ["", "No override trades yet."]
    won = sum(1 for t in closed if t["net"] > 0)
    lines += ["", f"{len(trades)} override trades, {len(closed)} closed: {won} won, net {sum(t['net'] for t in closed):+.4f} SOL.", "",
              "| Rule bent | Trades | Won | Net SOL |", "|---|---|---|---|"]
    for rule in sorted({t["rule"] for t in closed}):
        mine = [t for t in closed if t["rule"] == rule]
        lines.append(f"| {rule} | {len(mine)} | {sum(1 for t in mine if t['net'] > 0)} | {sum(t['net'] for t in mine):+.4f} |")
    lines += ["", "| When | Bot | Coin | Rule bent | Result | Exit |", "|---|---|---|---|---|---|"]
    for t in trades[-12:]:
        result = f"{t['net']:+.4f}" if t["closed"] else "open"
        lines.append(f"| {time.strftime('%m-%d %H:%M', time.localtime(t['ts_ms'] / 1000))} | [[{t['bot_id']}]] | {t['mint'][:6]} | {t['rule']} | "
                     f"{result} | {t['exit']} |")
    return lines


def write_council_note(scores: dict[str, Any]) -> None:
    """memory/Council.md: how often each specialist's and councilor's votes were right."""
    from strategies.council import AGENT_INFO, JOBS

    stamp = time.strftime("%Y-%m-%d %H:%M")
    base = scores.get("_base") or {}
    lines = ["# The specialists", "", f"Updated {stamp}. Detectives, researchers and mathematicians each give a quick read on every coin a sniper "
             "wants. Their reads never block or delay a trade (snipers act on their own rules, instantly; nothing is voted on). Each read is judged "
             "later by replaying a neutral trade from that moment: good if it made 5%+, bad if it lost 5%+, so we learn which signals matter. "
             f"{base.get('labelled', 0)} reads judged so far; {0 if base.get('good_rate') is None else 100 * base['good_rate']:.0f}% of those coins were good.", ""]
    for job in JOBS.values():
        lines += [f"## {job['title']}: {job['question']}", "", "| Specialist | What it checks | Reads judged | Right | Liked | Disliked |", "|---|---|---|---|---|---|"]
        for agent in job["agents"]:
            s = scores.get(agent) or {}
            lines.append(f"| {agent} | {AGENT_INFO.get(agent, '')} | {s.get('labelled', 0)} | {100 * s.get('accuracy', 0.5):.0f}% | {s.get('approve', 0)} | {s.get('veto', 0)} |")
        lines.append("")
    _write(VAULT / "Council.md", "\n".join(lines) + "\n")


def write_social_note(stats: list[dict[str, Any]], leads: list[tuple[Any, ...]]) -> None:
    """memory/Social.md: who calls coins on Telegram and DEX Screener, and what those coins did next (a lead, never a buy signal)."""
    stamp = time.strftime("%Y-%m-%d %H:%M")
    lines = ["# Social sources", "", f"Updated {stamp}. Every first mention of a coin by a source is a lead. Two hours later the lead is labelled "
             "from what the coin did: graduated, pumped (price x1.5), dumped (x0.5 first), flat, or unknown. Score = hits (graduated or pumped) "
             "over labelled leads, starting from a neutral 25%. Sources with 6+ labelled leads and a score under 12% stop producing leads.", "",
             "| Source | Leads | Labelled | Graduated | Pumped | Dumped | Score |", "|---|---|---|---|---|---|---|"]
    for r in stats[:60]:
        lines.append(f"| {r['source']} | {r['leads']} | {r['labelled']} | {r['graduated']} | {r['pumped']} | {r['dumped']} | {r['score']:.0%} |")
    lines += ["", "## Latest leads", "", "| When | Source | Coin | Curve at post | Outcome | Best after | Worst after |", "|---|---|---|---|---|---|---|"]
    for ts, key, mint, symbol, outcome, progress, gain, drop in leads:
        lines.append(f"| {time.strftime('%m-%d %H:%M', time.localtime(float(ts)))} | {key} | [[{symbol or mint[:6]}]] | "
                     f"{'' if progress is None else f'{progress:.0f}%'} | {outcome or 'waiting'} | {'' if gain is None else f'x{gain:.2f}'} | "
                     f"{'' if drop is None else f'x{drop:.2f}'} |")
    _write(VAULT / "Social.md", "\n".join(lines) + "\n")


async def write_vault(conn: aiosqlite.Connection) -> int:
    now = time.time()
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(now))
    written = 0
    names = {r[0]: (r[1] or "") for r in await _rows(conn, "SELECT mint_address, symbol FROM token_audit_cache WHERE symbol IS NOT NULL")}

    bots = await _rows(conn, "SELECT bot_id, strategy_type, generation, params_json, total_trades, winning_trades, net_pnl_lamports, profit_factor, "
                             "max_drawdown_pct, eligible_for_live, parent_a, parent_b FROM bot_genomes WHERE is_alive = 1 ORDER BY net_pnl_lamports DESC")
    for bot_id, strategy, gen, params_json, trades, wins, net, pf, dd, eligible, pa, pb in bots:
        params = orjson.loads(params_json)
        lessons = await _rows(conn, "SELECT ts_ms, title FROM decisions WHERE kind = 'lesson' AND bot_id = ? ORDER BY ts_ms DESC LIMIT 12", (bot_id,))
        recent = await _rows(conn, "SELECT entry_signal_ts_ms, mint_or_symbol, status, exit_reason, net_realized_pnl_lamports, net_realized_roi_pct "
                                   "FROM positions_ledger WHERE bot_id = ? ORDER BY entry_signal_ts_ms DESC LIMIT 12", (bot_id,))
        analysis = ANALYSIS_DIR / f"{bot_id}.md"
        lines = [f"# {bot_id}", "", f"Strategy: [[{strategy}]] · generation {gen}" + (f" · bred from [[{pa}]] and [[{pb}]]" if pa and pb else ""),
                 f"Updated {stamp}. Paper record: {trades} trades, {wins} won, net {_sol(net)}, profit factor {pf:.2f}, max drawdown {dd:.1f}%."
                 + (" Passed the out-of-sample gate." if eligible else ""), "", "## Entry and exit rules", "", "| Rule | Value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in params.items()]
        lines += ["", "## Lessons from its losses", ""] + ([f"- {time.strftime('%m-%d %H:%M', time.localtime(ts / 1000))} {t}" for ts, t in lessons] or ["- none yet"])
        lines += ["", "## Recent trades", "", "| Opened | Coin | Result | Net | Return |", "|---|---|---|---|---|"]
        for ts, mint, status, exit_reason, pnl, roi in recent:
            coin = names.get(mint) or mint[:6]
            lines.append(f"| {time.strftime('%m-%d %H:%M', time.localtime(ts / 1000))} | [[{coin}]] | {exit_reason or status} | {_sol(pnl)} | {roi or 0:+.1f}% |")
        if analysis.exists():
            lines += ["", "## Latest AI analysis", "", analysis.read_text(encoding="utf-8")]
        _write(VAULT / "Bots" / f"{bot_id}.md", "\n".join(lines) + "\n")
        written += 1

    lessons = await _rows(conn, "SELECT ts_ms, bot_id, mint, title FROM decisions WHERE kind = 'lesson' ORDER BY ts_ms DESC LIMIT 200")
    _write(VAULT / "Lessons.md", "\n".join(["# Lessons from losses", "", f"Newest first, updated {stamp}. Each line is one losing paper trade compared "
                                            "with the bot's winners; the entry model learns the same thing numerically.", ""]
                                           + [f"- {time.strftime('%m-%d %H:%M', time.localtime(ts / 1000))} [[{b}]] on [[{names.get(m) or (m or '')[:6]}]]: {t}"
                                              for ts, b, m, t in lessons]) + "\n")

    model_lines = ["# Models", "", f"Updated {stamp}.", ""]
    for path in sorted(MODEL_DIR.glob("entry_*.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        drivers = sorted(m.get("weights", {}).items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
        model_lines += [f"## Entry model: [[{m['strategy']}]]", "",
                        f"Trained on {m['trained_on']} trades, base win rate {m['base_rate']:.0%}, held-out AUC {m['auc']:.2f}, "
                        f"{'gating entries' if m['trusted'] else 'observing only'}.", "",
                        "Strongest drivers: " + ", ".join(f"{k} ({'helps' if w > 0 else 'hurts'})" for k, w in drivers), ""]
    rug = MODEL_DIR / "rug_model.json"
    if rug.exists():
        model_lines += ["## Rug model", "", f"Source: {json.loads(rug.read_text(encoding='utf-8')).get('source', '?')}", ""]
    _write(VAULT / "Models.md", "\n".join(model_lines) + "\n")

    wallets = await _rows(conn, "SELECT wallet_address, label, discovery_source, follower_2s_win_rate, external_pnl_sol, twitter, is_blacklisted "
                                "FROM tracked_wallets ORDER BY is_blacklisted, COALESCE(external_pnl_sol, 0) DESC, follower_2s_win_rate DESC LIMIT 150")
    _write(VAULT / "Wallets.md", "\n".join(["# Tracked wallets", "", f"Updated {stamp}. Source: CabalSpy seed list and the bot's own harvester.", "",
                                            "| Wallet | Name | Source | Win rate | 30 d PnL | X | Status |", "|---|---|---|---|---|---|---|"]
                                           + [f"| `{w[:6]}…{w[-4:]}` | {lab} | {src} | {wr:.0%} | {'' if pnl is None else f'{pnl:+.1f} SOL'} | {tw or ''} | {'bait' if bl else 'tracked'} |"
                                              for w, lab, src, wr, pnl, tw, bl in wallets]) + "\n")

    day = time.strftime("%Y-%m-%d", time.localtime(now))
    day_start = int(time.mktime(time.strptime(day, "%Y-%m-%d")) * 1000)
    closed = await _rows(conn, "SELECT bot_id, mint_or_symbol, exit_reason, net_realized_pnl_lamports FROM positions_ledger WHERE closed_ts_ms >= ? ORDER BY closed_ts_ms", (day_start,))
    events = await _rows(conn, "SELECT ts_ms, title FROM decisions WHERE kind IN ('model', 'cooloff') AND ts_ms >= ? ORDER BY ts_ms", (day_start,))
    total = sum(int(r[3] or 0) for r in closed)
    _write(VAULT / "Journal" / f"{day}.md", "\n".join([f"# {day}", "", f"{len(closed)} paper trades closed, net {_sol(total)}. Updated {stamp}.", "", "## Trades", ""]
                                                      + [f"- [[{b}]] {names.get(m) or m[:6]}: {e} {_sol(p)}" for b, m, e, p in closed]
                                                      + ["", "## Model and risk events", ""] + [f"- {time.strftime('%H:%M', time.localtime(ts / 1000))} {t}" for ts, t in events]) + "\n")

    _write(VAULT / "Home.md", "\n".join([
        "# Trench Bot memory", "", f"Updated {stamp}. Written by the trainer every 15 minutes from the bot's database.", "",
        "- [[Lessons]]: what each loss taught", "- [[Models]]: what the learning models currently believe", "- [[Wallets]]: smart money being tracked",
        "- [[Social]]: who calls coins on Telegram and DEX Screener, and what those coins did next", "- [[Survey]]: every bot at a glance",
        "- [[Council]]: the specialists who vote on every trade, and how often they were right",
        "- Training/: every training session's report; Notes/Research: what the replay has taught so far",
        f"- [[Journal/{day}|Today's journal]]", "", "## Bots, best first", ""] + [f"- [[{b[0]}]] ({b[1]}) {_sol(b[6])}, {b[4]} trades" for b in bots]
        + ["", "Your own notes go in Notes/ and are never overwritten."]) + "\n")
    (VAULT / "Notes").mkdir(parents=True, exist_ok=True)
    await write_survey(conn)
    return written
