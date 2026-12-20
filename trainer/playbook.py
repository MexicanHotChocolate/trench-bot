"""The golden path: an hourly review that turns the bot's own numbers into a short playbook in memory/Playbook.md.

Token-light by design: the AI gets aggregates only (per-strategy results, exit-reason outcomes, which entry signals the
losses keep missing, what the entry model learned, shadow-trade win rates), never raw logs, so each review is roughly
1-2k tokens. The playbook is for people and for later AI analysis; the numbers that actually gate trades stay in the
entry model, which the same data trains every 15 minutes.
"""

from __future__ import annotations

import collections
import json
import time
from typing import Any

import aiosqlite
import orjson

from brain.llm import AIRouter
from config import DATA_DIR, Settings
from trainer.learning import EntryModel
from trainer.memory_vault import VAULT

PROMPT = """You coach a team of paper-trading bots that buy pump.fun coins near the end of their bonding curve. Using only the
numbers below, write the team's playbook. Be specific and short; no generic trading advice.

{facts}

Write Markdown with exactly these sections:
## Golden path
(3-5 bullets: the entry conditions that the numbers say win, with thresholds)
## Avoid
(3-5 bullets: the conditions behind the losses, with thresholds)
## Exits
(2-3 bullets on which exits make or lose money)
## Next experiments
(2-3 bullets: concrete rule changes to test next)
## Social leads
(1-3 bullets: which kinds of sources look useful or useless so far; posts are leads, never buy signals)
If a section has too little data, say so in one line."""


async def _rows(conn: aiosqlite.Connection, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    async with conn.execute(sql, params) as cur:
        return list(await cur.fetchall())


async def collect_facts(conn: aiosqlite.Connection, shadow: dict[str, Any] | None = None) -> str:
    lines = []
    for strategy, n, wins, net, avg_roi in await _rows(conn, """SELECT strategy_type, COUNT(*), SUM(net_realized_pnl_lamports > 0),
            SUM(net_realized_pnl_lamports), AVG(net_realized_roi_pct) FROM positions_ledger WHERE closed_ts_ms IS NOT NULL
            AND status != 'REVERTED_ENTRY' GROUP BY strategy_type"""):
        lines.append(f"- {strategy}: {n} closed trades, {wins} won, net {int(net or 0) / 1e9:+.4f} SOL, average return {avg_roi or 0:+.1f}%")
    exits = await _rows(conn, """SELECT exit_reason, COUNT(*), AVG(net_realized_roi_pct) FROM positions_ledger WHERE closed_ts_ms IS NOT NULL
            GROUP BY exit_reason ORDER BY COUNT(*) DESC LIMIT 8""")
    if exits:
        lines.append("Exit reasons (count, average return): " + "; ".join(f"{r or 'none'} {c} ({a or 0:+.1f}%)" for r, c, a in exits))
    missed = collections.Counter()
    for (body,) in await _rows(conn, "SELECT body_json FROM decisions WHERE kind = 'lesson' ORDER BY ts_ms DESC LIMIT 200"):
        for ev in orjson.loads(body or "{}").get("evidence", [])[:2]:
            missed[f"{ev['label']} too {ev['direction']} (winners {ev['winners_low']}-{ev['winners_high']})"] += 1
    if missed:
        lines.append("What losing entries most often had wrong vs winners: " + "; ".join(f"{k} x{v}" for k, v in missed.most_common(6)))
    for strategy in ("final_stretch", "wallet_convergence"):
        m = EntryModel.load(strategy)
        if m is not None:
            drivers = ", ".join(f"{k} {'helps' if w > 0 else 'hurts'} ({w:+.2f})" for k, w in m.top_drivers(5))
            lines.append(f"Entry model {strategy}: trained on {m.trained_on} outcomes, base win rate {m.base_rate:.0%}, held-out AUC {m.auc:.2f}, "
                         f"{'trusted' if m.trusted else 'not trusted'}. Drivers: {drivers}")
    if shadow:
        lines.append(f"Shadow trades (every checked coin, labelled by what happened next): {shadow.get('n', 0)} samples, win rate {shadow.get('win_rate', 0):.0%}")
    skips = await _rows(conn, """SELECT json_extract(body_json, '$.key'), COUNT(*) FROM decisions WHERE kind = 'skip' AND ts_ms > ?
            GROUP BY 1 ORDER BY 2 DESC LIMIT 5""", (int((time.time() - 86400) * 1000),))
    if skips:
        lines.append("Signals skipped in the last day: " + "; ".join(f"{k} x{c}" for k, c in skips))
    lines += _research_facts()
    lines += _replay_facts()
    lines += await _social_facts(conn)
    lines += _survey_facts()
    return "\n".join(lines) or "No closed trades yet."


def _research_facts() -> list[str]:
    """What the trenching research says and what held up on our own coins (memory/Notes/Trenching research 2026-11-19.md)."""
    return [
        "Trenching research, checked on our coins (held up):",
        "- Heavy one-sided buying is a dump warning; entries in consolidation (buy/sell under 1.3) did best (+15% vs about +4%).",
        "- Slow, steady coins beat fast fills: watched 5-15 min before entry +14% vs +4% under 5 min.",
        "- Hot and cold markets last 1-2 h: after a cold 2 h coins averaged -10%, after a warm one +7%. Not trading is a valid decision.",
        "- Most coins that reach 80-90% graduate, yet holding loses on average: the dumps in the tail, not the graduation odds, decide.",
        "- After graduation the BOOST buying lifts the price for about 3-5 minutes, then it collapses.",
        "- Copying good wallets helps a little (about 7 points better than random) but is not profitable alone.",
        "Research claims that did NOT hold up on our coins: dip buying (40-50% pullbacks lost on every variant and day), "
        "graduating within 10 minutes being better (fast coins did worse), fewer trades being better (only at 60% of the curve).",
    ]


def _replay_facts() -> list[str]:
    """What replaying every recorded coin taught (data/training/insights.json, refreshed by training sessions)."""
    try:
        ins = json.loads((DATA_DIR / "training" / "insights.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = [f"Replay of {ins.get('coins')} coins over {ins.get('days')} days ({ins.get('policy')}):"]
    for r in ins.get("by_level") or []:
        out.append(f"  bought at {r['level']}%: {r['coins']} coins, graduated {r['graduated_pct']}%, dumped {r['dump_pct']}%, average {r['mean_pct']:+.1f}%"
                   + (f", average without dumps {r['mean_without_dumps_pct']:+.1f}%" if r.get("mean_without_dumps_pct") is not None else ""))
    hours = [h for h in ins.get("by_hour") or [] if h.get("coins", 0) >= 10]
    if hours:
        best = sorted(hours, key=lambda h: -h["mean_pct"])[:3]
        worst = sorted(hours, key=lambda h: h["mean_pct"])[:3]
        out.append("  best UTC hours: " + ", ".join(f"{h['utc_hour']:02d}h {h['mean_pct']:+.0f}% ({h['coins']} coins)" for h in best)
                   + "; worst: " + ", ".join(f"{h['utc_hour']:02d}h {h['mean_pct']:+.0f}% ({h['coins']} coins)" for h in worst))
    dump = ins.get("dump_model") or {}
    if dump.get("summary"):
        out.append(f"  {dump['summary']}")
    return out


async def _social_facts(conn: aiosqlite.Connection) -> list[str]:
    try:
        rows = await _rows(conn, """SELECT source_key, COUNT(*), SUM(outcome IS NOT NULL AND outcome != 'unknown'), SUM(outcome IN ('graduated', 'pumped')),
                SUM(outcome = 'dumped'), SUM(outcome = 'late') FROM social_leads GROUP BY source_key HAVING COUNT(*) >= 2 ORDER BY 3 DESC LIMIT 10""")
    except Exception:
        return []
    if not rows:
        return []
    return ["Social sources (a post is a lead, never a buy; outcome two hours after the post): " + "; ".join(
        f"{k} {n} coins, {h or 0} went up, {d or 0} dumped, {late or 0} late of {lab or 0} labelled" for k, n, lab, h, d, late in rows)]


def _survey_facts() -> list[str]:
    path = VAULT / "Survey.md"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    rows = [line for line in text.splitlines() if line.startswith("| [[Bot_")]
    if not rows:
        return []
    verdicts = collections.Counter(line.split("|")[3].strip() for line in rows)
    return ["Bot survey verdicts: " + ", ".join(f"{v} x{n}" for v, n in verdicts.most_common())]


async def write_playbook(conn: aiosqlite.Connection, settings: Settings, shadow: dict[str, Any] | None = None) -> str:
    facts = await collect_facts(conn, shadow)
    router = AIRouter.from_settings(settings)
    try:
        text = await router.generate(PROMPT.format(facts=facts), want_json=False, max_tokens=1200, smart=True)
        used = router.model
    finally:
        await router.aclose()
    if not text:
        return "no AI provider answered"
    stamp = time.strftime("%Y-%m-%d %H:%M")
    VAULT.mkdir(parents=True, exist_ok=True)
    (VAULT / "Playbook.md").write_text(f"# Playbook\n\nUpdated {stamp} by {used} from the bot's own numbers.\n\n{text.strip()}\n\n## The numbers it used\n\n{facts}\n",
                                       encoding="utf-8")
    return f"playbook updated by {used}"
