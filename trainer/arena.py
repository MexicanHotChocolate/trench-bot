"""Compete mode: 3-4 AI traders race for a set time, on their own, with real stakes.

* Only in a match may traders ignore the training rules. Each competitor is an AI that reads the live coin table, its own
  journal and the team's shared memory, and decides what to buy (capped per trade), when to sell and how to set its own
  exits, writing out its full reasoning every time. That reasoning is stored (table arena_thoughts) and shown in the app.
* Real stakes, told to every competitor:
  - Score = net SOL profit + rewards - penalties.
  - Rewards: winning streaks, big wins, and a method proving itself. The winner's proven methods and exit settings become
    lessons every training bot tries.
  - Penalties: losing streaks (with a timeout), big losses, and burning the whole stake (it refills so the bot keeps
    trading, with a severe penalty). The last place loses its private journal.
* A method reaches the shared memory only if it works: METHOD_MIN_TRADES closed trades, METHOD_MIN_NET_SOL profit or more,
  and at least half of them won.
* While a match runs the helpers stop: no training sessions, market reading, social leads or wallet harvest, and the
  bots that are not competing do not trade. Competitors are on their own with their memory and skills.

The engine executes the orders (ACTIONs arena_buy / arena_sell) with its usual simulated fills and exit rules, and keeps
each competitor's stake separate (data/arena/match.json).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import time
import uuid
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import orjson

from background import Jobs
from config import DATA_DIR

logger = logging.getLogger("trench.arena")

ARENA_DIR = DATA_DIR / "arena"
MATCH_PATH = ARENA_DIR / "match.json"  # read by the engine
SHARED_MEMORY_PATH = ARENA_DIR / "shared_memory.json"
SEEDS_PATH = ARENA_DIR / "seeds.json"  # champions' exit settings: extra lessons for the rule search
JOURNAL_DIR = ARENA_DIR / "journals"
VAULT_NOTE = Path(__file__).resolve().parents[1] / "memory" / "Shared memory.md"
COMPETE_DIR = Path(__file__).resolve().parents[1] / "memory" / "Compete"  # one full transcript per match

MIN_TRADE_SOL = 0.08  # the engine's smallest paper trade
WIN_STREAK_BONUS = {3: 0.02, 5: 0.05}  # then +0.05 at every further 5 in a row
LOSS_STREAK_PENALTY = {3: (0.02, 300.0), 5: (0.05, 900.0)}  # (points, timeout s); then at every further 5 in a row
BIG_WIN = ((100.0, 0.03), (50.0, 0.01))  # (ROI % at least, bonus)
BIG_LOSS = (-50.0, 0.02)  # (ROI % at most, penalty)
BUST_PENALTY = 0.25
METHOD_PROVEN_BONUS = 0.05
METHOD_MIN_TRADES = 4
METHOD_MIN_NET_SOL = 0.04
MAX_OPEN = 3
# In a match there is no automatic exit at all (self-discovery): the only setting a competitor may change about itself is how long
# it rides a coin after graduation, because a graduated coin is sold on the DEX pool by the engine.
EXIT_KEYS = ("post_grad_hold_s",)
# Competitors think hundreds of times a match: free providers only, Groq first (fast; 8 keys, each 1000 requests a day and 8000 tokens
# a minute per model); Gemini's free quota is small. "deep" asks Groq's larger model (openai/gpt-oss-120b) first; when it is busy,
# or in "fast" matches, Groq's small model answers, then Gemini, then the local model.
ARENA_AI_ORDER = ("groq", "gemini", "ollama")
HISTORY_EVERY_S = 10.0  # the live table holds only the present: sample each coin's curve this often...
HISTORY_KEEP_S = 360.0  # ...and keep 6 minutes, so a competitor sees how a coin got where it is
HOLDING_THINK_S = 20.0  # with open positions and no stop loss, a competitor looks again this often
CLOSING_WAIT_S = 90.0  # at the bell, open positions are sold; their results count before the match is settled


# --------------------------------------------------------------------------- scoring (pure)


def new_competitor(bot_id: str, now_ms: int) -> dict[str, Any]:
    return {"bot_id": bot_id, "since_ms": now_ms, "score": 0.0, "net_sol": 0.0, "trades": 0, "wins": 0, "streak": 0, "busts": 0,
            "timeout_until": 0.0, "methods": {}, "last_think": 0.0, "decisions": 0, "rewards": 0.0, "penalties": 0.0}


def score_trade(c: dict[str, Any], net_sol: float, roi_pct: float, now: float) -> list[tuple[str, float, str]]:
    """Book one closed trade on a competitor and return the rewards and penalties it earned: (kind, points, detail)."""
    events: list[tuple[str, float, str]] = []
    c["trades"] += 1
    c["net_sol"] += net_sol
    c["score"] += net_sol
    won = net_sol > 0
    if won:
        c["wins"] += 1
        c["streak"] = c["streak"] + 1 if c["streak"] > 0 else 1
        bonus = WIN_STREAK_BONUS.get(c["streak"]) or (0.05 if c["streak"] > 5 and c["streak"] % 5 == 0 else 0.0)
        if bonus:
            events.append(("reward", bonus, f"{c['streak']} winning trades in a row"))
        for floor, extra in BIG_WIN:
            if roi_pct >= floor:
                events.append(("reward", extra, f"a trade up {roi_pct:.0f}%"))
                break
    else:
        c["streak"] = c["streak"] - 1 if c["streak"] < 0 else -1
        losses = -c["streak"]
        hit = LOSS_STREAK_PENALTY.get(losses) or ((0.05, 900.0) if losses > 5 and losses % 5 == 0 else None)
        if hit:
            points, timeout = hit
            c["timeout_until"] = max(c["timeout_until"], now + timeout)
            events.append(("penalty", -points, f"{losses} losing trades in a row: {int(timeout // 60)}-minute timeout"))
        if roi_pct <= BIG_LOSS[0]:
            events.append(("penalty", -BIG_LOSS[1], f"a trade down {abs(roi_pct):.0f}%"))
    for _kind, points, _detail in events:
        c["score"] += points
        if points > 0:
            c["rewards"] += points
        else:
            c["penalties"] += -points
    return events


def book_method(c: dict[str, Any], name: str, net_sol: float) -> bool:
    """Count a closed trade for the method it tested. True once, the moment the method proves itself."""
    m = c["methods"].setdefault(name, {"description": "", "trades": 0, "wins": 0, "net_sol": 0.0, "proven": False})
    m["trades"] += 1
    m["wins"] += int(net_sol > 0)
    m["net_sol"] += net_sol
    if not m["proven"] and m["trades"] >= METHOD_MIN_TRADES and m["net_sol"] >= METHOD_MIN_NET_SOL and m["wins"] * 2 >= m["trades"]:
        m["proven"] = True
        return True
    return False


def bust(c: dict[str, Any], now_ms: int) -> tuple[str, float, str]:
    """The competitor burned its whole stake: it refills (trading goes on) with a severe penalty."""
    c["busts"] += 1
    c["since_ms"] = now_ms
    c["score"] -= BUST_PENALTY
    c["penalties"] += BUST_PENALTY
    return ("penalty", -BUST_PENALTY, f"burned its whole stake (bust {c['busts']}): stake refilled, severe penalty")


def ranking(competitors: Mapping[str, Mapping[str, Any]]) -> list[str]:
    return sorted(competitors, key=lambda b: (-competitors[b]["score"], -competitors[b]["net_sol"], b))


# --------------------------------------------------------------------------- the market as a competitor sees it (pure)


def curve_story(samples: Sequence[tuple[float, float]], now: float) -> tuple[list[float | None], float | None]:
    """From (ts, curve %) samples: the curve about 5, 2 and 1 minutes ago (the nearest sample within 15 s; None when the coin
    was not seen then) and the high of the samples."""
    ago = []
    for back in (300.0, 120.0, 60.0):
        at = now - back
        best = min(samples, key=lambda sample: abs(sample[0] - at), default=None)  # the sample nearest that moment, if one is close
        ago.append(best[1] if best is not None and abs(best[0] - at) <= 15.0 else None)
    return ago, max((p for _, p in samples), default=None)


def describe_coin(cid: str, r: Mapping[str, Any]) -> str:
    """One readable line per coin, from a token-state record (dict of the table's fields)."""
    def f(x: Any, nd: int = 1) -> str:
        try:
            v = float(x)
        except (TypeError, ValueError):
            return "?"
        return "?" if v != v else f"{v:.{nd}f}"

    buy, sell = r.get("buy_sol") or (0, 0, 0, 0), r.get("sell_sol") or (0, 0, 0, 0)
    net = [float(b) - float(s) for b, s in zip(buy, sell, strict=False)]
    ago = r.get("curve_ago")
    trail = (f" (5m/2m/1m ago {'/'.join('?' if x is None else f'{x:.1f}' for x in ago)}%, 6-min high {f(r.get('curve_high'))}%)" if ago else "")
    dev = r.get("worst_dev")
    flags = f" | smart wallets bought (90 s): {int(r.get('tracked_buyers_90') or 0)}"
    if dev:
        flags += f" | WORST DEV: this creator's coins dumped or rugged {dev.get('dumped_or_rugged')} of {dev.get('seen')} seen"
    return (f"{cid} {r.get('symbol') or '?'} | curve {f(r.get('progress_pct'))}%{trail} | age {f(float(r.get('observed_s') or 0) / 60, 0)} min | "
            f"mcap {f(r.get('mcap_sol'), 0)} SOL | net buying 10s/30s/60s/5m {net[0]:+.1f}/{net[1]:+.1f}/{net[2]:+.1f}/{net[3]:+.1f} SOL | "
            f"buys/sells 60s {int(r.get('buys_60s') or 0)}/{int(r.get('sells_60s') or 0)} | buyers 60s {int(r.get('unique_buyers_60s') or 0)} "
            f"(distinct share {f(r.get('unique_buyer_ratio_60'), 2)}) | wallet variety {f(r.get('signer_ratio'), 2)} | bundled {f(r.get('slot0_bundler_pct'))}% "
            f"top10 {f(r.get('top10_pct'))}% creator holds {f(r.get('dev_pct'))}% creator sold {f(r.get('dev_sold_pct'), 2)}% | "
            f"biggest sell 60s {f(r.get('max_sell_pct_60'), 2)}% of supply | rug risk {f(r.get('p_rug'), 2)} | curve speed {f(r.get('velocity_sol_s'), 3)} SOL/s"
            f"{flags}")


def validate_actions(raw: Any, *, candidates: Mapping[str, str], holding: Mapping[str, str], cap_sol: float, open_count: int,
                     timeout: bool) -> tuple[list[dict[str, Any]], list[str]]:
    """Turn the AI's answer into orders the engine may execute. ``candidates``/``holding``: short id -> mint.
    Returns (orders, notes about anything refused)."""
    orders, refused = [], []
    slots = MAX_OPEN - open_count
    for a in raw if isinstance(raw, list) else []:
        if not isinstance(a, dict):
            continue
        kind = str(a.get("type") or "").lower()
        cid = str(a.get("coin") or "").strip()
        if kind == "buy":
            if timeout:
                refused.append(f"buy {cid}: in a timeout after a losing streak")
                continue
            if cid not in candidates:
                refused.append(f"buy {cid}: not a coin in the list")
                continue
            if cid in holding or any(o["mint"] == candidates[cid] for o in orders):
                refused.append(f"buy {cid}: already holding it")
                continue
            if slots <= 0:
                refused.append(f"buy {cid}: already {MAX_OPEN} open trades")
                continue
            try:
                size = float(a.get("size_sol") or MIN_TRADE_SOL)
            except (TypeError, ValueError):
                size = MIN_TRADE_SOL
            size = min(max(size, MIN_TRADE_SOL), cap_sol)
            orders.append({"type": "buy", "mint": candidates[cid], "coin": cid, "size_sol": round(size, 4),
                           "method": str(a.get("method") or "unnamed")[:60], "why": str(a.get("why") or "")[:300],
                           "exit_plan": str(a.get("exit_plan") or "")[:240]})
            slots -= 1
        elif kind == "plan":
            if cid not in holding or not str(a.get("exit_plan") or "").strip():
                refused.append(f"plan {cid}: not holding it" if cid not in holding else f"plan {cid}: no plan given")
                continue
            orders.append({"type": "plan", "mint": holding[cid], "coin": cid, "exit_plan": str(a.get("exit_plan"))[:240]})
        elif kind == "sell":
            if cid not in holding:
                refused.append(f"sell {cid}: not holding it")
                continue
            try:
                fraction = float(a.get("fraction", 1.0))
            except (TypeError, ValueError):
                fraction = 1.0
            orders.append({"type": "sell", "mint": holding[cid], "coin": cid, "fraction": min(max(fraction, 0.1), 1.0), "why": str(a.get("why") or "")[:300]})
    return orders, refused


# --------------------------------------------------------------------------- prompt (pure)


RULES_TEXT = """You are {bot_id}, an AI trader in a live trading competition on pump.fun memecoins that are still on their bonding curve
(they graduate to a DEX pool at 100%). Paper SOL, but the results are real for you: they decide what you keep.

STAKES
- Score = your net SOL profit + rewards - penalties. The leaderboard ranks by score.
- Rewards: +0.02 for 3 winning trades in a row, +0.05 for 5 (and every 5 more); +0.01 for a trade up 50%+, +0.03 for a trade up 100%+;
  +0.05 when one of your methods proves itself ({min_trades}+ trades, +{min_net} SOL or more, half or more won). Only proven methods are
  written to the team's shared memory; everything else stays in your private journal.
- Penalties: -0.02 and a 5-minute timeout after 3 losing trades in a row, -0.05 and 15 minutes after 5; -0.02 for a trade down 50%+;
  -0.25 if you burn your whole stake (it refills so you can keep trading, but it hurts badly).
- Waiting is never penalized and never causes a timeout: penalties and timeouts come only from losing trades. Trade when you believe
  the odds are with you, not to fill time.
- At the end the winner's proven methods and exit settings become lessons every bot in training tries. The last place loses its private
  journal: everything it learned in this match is erased.

FREEDOM AND LIMITS
- In this match you may ignore every rule you were trained with. Find what works. Treat every buy as a test of a named method
  (a short name plus what it is), keep what works, drop what does not, invent new methods when the market changes.
- Hard limits: at most {cap} SOL per trade (at least {min_trade}), at most {max_open} open trades, only coins from the list below.
- Trading costs about 2.5% per round trip. Graduation sells at about 93% of the final curve price. Most coins never graduate.
- A position shows about -3% right after you buy: that is the cost of buying and selling, not the coin falling. Selling then only locks
  in the cost. Judge a position by where the coin is going, not by that first -3%.
- NO STOP LOSS and no automatic exit of any kind: this is self-discovery. Nothing sells for you while a coin is on its curve, not on a dump,
  not on a stall, not after an hour. You decide every sell. While you hold a coin you get to look again every {holding_think:.0f} seconds.
- The one automatic step: a coin that graduates (100%) is sold on the DEX pool after your post-graduation hold ("set_exits":
  {{"post_grad_hold_s": seconds}}, default 120; recorded pools averaged x1.4 at 2 minutes and fell after 5).
- At the end of the match every open position is sold at the market and counts in your score: holding a loser does not hide it.
- You are on your own: no helper bots run during the match. Use your memory and skills.

HOW YOU TRADED IN TRAINING (habits, not rules: in this match nothing applies them for you, not even the exits; use, change or drop them):
{skills}
Coins you can buy have ids c1, c2, ...; positions you hold have ids p1, p2, ... (sell by position id).
"""

ANSWER_TEXT = """
Answer with one JSON object and nothing else:
{{"thinking": "...", "actions": [{{"type": "buy", "coin": "<coin id>", "size_sol": <SOL>, "method": "<method name>", "why": "...",
  "exit_plan": "<when you will sell>"}}, {{"type": "sell", "coin": "<position id>", "fraction": <0.1-1>, "why": "..."}},
  {{"type": "plan", "coin": "<position id>", "exit_plan": "<your revised plan>"}}], "methods": [{{"name": "<method name>", "description": "<what it is>"}}],
 "set_exits": {{"post_grad_hold_s": <seconds>}}}}
Every buy needs an "exit_plan": the curve level, signs or time that will make you sell, or holding to graduation. Nothing sells for you,
so that plan is your only exit; you see it on every later look, and "plan" revises it when you have a reason to.
Name each method after what it does (for example "steady climb 75-85%" or "fade the spike"), and reuse the same name when you test it again.
"actions", "methods" and "set_exits" may be empty. "thinking" is for the user, who reads it and builds on it: write your genuine reasoning in
plain sentences, what you see in the numbers right now (cite them), which coins you compared and why you picked or skipped them, how your
recent results change your plan, what you expect to happen and what would prove you wrong. No filler, do not repeat these instructions.
"""


def build_prompt(c: Mapping[str, Any], *, rules_text: str, standing: str, journal: str, shared: str, positions: str, market: str,
                 time_left_min: float) -> str:
    return (rules_text + f"\nTIME LEFT IN THE MATCH: {time_left_min:.0f} min\n\nYOUR STANDING\n{standing}\n\nYOUR PRIVATE JOURNAL\n{journal}\n\n"
            f"SHARED MEMORY (proven methods and lessons)\n{shared}\n\nYOUR OPEN POSITIONS\n{positions}\n\nMARKET NOW (coins on the curve)\n{market}\n" + ANSWER_TEXT)


# --------------------------------------------------------------------------- memory files


def _read(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))


def load_journal(bot_id: str) -> dict[str, Any]:
    j = _read(JOURNAL_DIR / f"{bot_id}.json", {})
    return {"methods": j.get("methods") or {}, "notes": j.get("notes") or [], "outcomes": j.get("outcomes") or [], "matches": j.get("matches") or []}


def save_journal(bot_id: str, journal: Mapping[str, Any]) -> None:
    _write(JOURNAL_DIR / f"{bot_id}.json", {**journal, "notes": list(journal.get("notes") or [])[-30:], "outcomes": list(journal.get("outcomes") or [])[-40:]})


def load_shared() -> dict[str, Any]:
    s = _read(SHARED_MEMORY_PATH, {})
    return {"methods": s.get("methods") or [], "champions": s.get("champions") or []}


def write_vault_note(shared: Mapping[str, Any]) -> None:
    lines = ["# Shared memory", "", "What the competitors proved in Compete mode. A method lands here only after it worked: "
             f"{METHOD_MIN_TRADES}+ closed trades, +{METHOD_MIN_NET_SOL} SOL or more, half or more won. Every competitor reads this before each decision.", ""]
    lines += ["## Proven methods", ""] + ([f"- **{m['name']}** ({m['by']}, match {m['match']}): {m.get('description') or 'no description'}. "
                                           f"{m['trades']} trades, {m['wins']} won, {m['net_sol']:+.4f} SOL." for m in shared.get("methods") or []]
                                          or ["None yet."])
    lines += ["", "## Champions", ""] + ([f"- Match {c['match']}: **{c['bot_id']}**, score {c['score']:+.4f}, net {c['net_sol']:+.4f} SOL." for c in shared.get("champions") or []]
                                         or ["No match finished yet."])
    with contextlib.suppress(Exception):
        from trainer import librarian

        lines += librarian.note_lines(librarian.load())
    with contextlib.suppress(OSError):
        VAULT_NOTE.parent.mkdir(parents=True, exist_ok=True)
        VAULT_NOTE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def match_report(match: Mapping[str, Any], ranking_rows: list[Mapping[str, Any]], events: list[tuple[Any, ...]],
                 thoughts: list[tuple[Any, ...]]) -> str:
    """A whole match as one readable note: the result, every reward and penalty, and every competitor's full reasoning in order.
    ``events``: (ts, bot_id, kind, points, detail); ``thoughts``: (ts, bot_id, model, thinking, actions_json)."""
    def clock(ts: Any) -> str:
        return time.strftime("%H:%M:%S", time.localtime(float(ts)))

    cfg = match.get("config") or {}
    started, ends = float(match["started"]), float(match["ends"])
    mode = ("deep thinking" if cfg["deep"] else "fast thinking") if "deep" in cfg else "thinking mode not recorded"
    models: dict[str, int] = {}
    for t in thoughts:
        models[str(t[2] or "no answer")] = models.get(str(t[2] or "no answer"), 0) + 1
    lines = [f"# Match {match['match_id']}", "",
             f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(started))}, {(ends - started) / 60:.0f} min, {len(ranking_rows)} competitors, "
             f"{cfg.get('stake_sol')} SOL stake each, at most {cfg.get('max_trade_sol')} SOL a trade, {mode}, no stop loss. Status: {match.get('status')}.", "",
             "Answers written by: " + (", ".join(f"{m} ({n})" for m, n in sorted(models.items(), key=lambda kv: -kv[1])) or "nobody"), "",
             "## Result", "", "| Rank | Bot | Score | Net SOL | Trades | Won | Rewards | Penalties | Busts |", "|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(ranking_rows, start=1):
        lines.append(f"| {i} | {r['bot_id']} | {float(r['score']):+.4f} | {float(r['net_sol']):+.4f} | {r['trades']} | {r['wins']} | "
                     f"+{float(r['rewards']):.2f} | -{float(r['penalties']):.2f} | {r['busts']} |")
    lines += ["", "## Events", ""]
    for ts, bot_id, kind, points, detail in events:
        lines.append(f"- {clock(ts)} {bot_id or 'referee'} {kind}{f' {float(points):+.4f}' if points else ''}: {detail}")
    lines += ["", "## Thinking", "", "Every decision, oldest first, exactly as each competitor wrote it.", ""]
    for ts, bot_id, model, thinking, actions in thoughts:
        lines += [f"### {clock(ts)} {bot_id} ({model or 'no model'})", "", str(thinking or "").strip(), ""]
        try:
            acts = json.loads(actions or "{}")
        except ValueError:
            acts = {}
        for o in acts.get("orders") or []:
            if o.get("type") == "buy":
                lines.append(f"- **Buy** {o.get('coin')} ({o.get('mint')}) for {o.get('size_sol')} SOL, testing \"{o.get('method')}\": {o.get('why') or ''}"
                             + (f" Exit plan: {o['exit_plan']}" if o.get("exit_plan") else ""))
            elif o.get("type") == "plan":
                lines.append(f"- **New exit plan** for {o.get('coin')} ({o.get('mint')}): {o.get('exit_plan')}")
            else:
                lines.append(f"- **Sell** {round(100 * float(o.get('fraction') or 1))}% of {o.get('coin')} ({o.get('mint')}): {o.get('why') or ''}")
        lines += [f"- Refused: {x}" for x in acts.get("refused") or []]
        if not acts.get("orders") and not acts.get("refused"):
            lines.append("- No trade.")
        lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the service (inside the trainer)


class ArenaService:
    def __init__(self, svc: Any) -> None:
        self.jobs = Jobs(logger)
        self.svc = svc
        self.match: dict[str, Any] | None = None
        self.competitors: dict[str, dict[str, Any]] = {}
        self.journals: dict[str, dict[str, Any]] = {}
        self.booked: set[str] = set()
        self.position_methods: dict[str, str] = {}  # "bot|mint" -> method of the open trade
        self.position_plans: dict[str, str] = {}  # "bot|mint" -> the competitor's own exit plan for it
        self.inflight: set[str] = set()
        self.recent_events: list[dict[str, Any]] = []
        self.llm: Any = None
        self._names: dict[str, str] = {}
        self.paths: dict[str, list[float]] = {}  # "bot|mint" -> curve % at each look while held
        self._creator_of: dict[str, str] = {}  # mint -> creator address (for the worst-devs flag)
        self._knowledge: tuple[float, dict[str, Any] | None] = (0.0, None)  # (file mtime, the librarian's knowledge)
        self.history: dict[bytes, deque[tuple[float, float]]] = {}  # raw mint -> (ts, curve %) every HISTORY_EVERY_S
        self._last_sample = 0.0

    @property
    def active(self) -> bool:
        return bool(self.match and self.match.get("status") == "running")

    # ------------------------------------------------------------------ control

    async def start(self, config: Mapping[str, Any]) -> str:
        if self.active:
            return "a match is already running"
        bots = [str(b) for b in (config.get("bots") or [])][:4]
        async with self.svc.conn.execute("SELECT bot_id FROM bot_genomes WHERE is_alive = 1 AND strategy_type = 'final_stretch'") as cur:
            allowed = {r[0] for r in await cur.fetchall()}
        bots = [b for b in bots if b in allowed]
        if len(bots) < 2:
            return "pick 2 to 4 Final Stretch bots to compete"
        marks = ",".join("?" * len(bots))
        async with self.svc.conn.execute(  # only the competitors need a clean slate: other bots' trades keep their normal exits
            f"SELECT DISTINCT bot_id FROM positions_ledger WHERE status IN ('OPEN', 'PARTIAL', 'AWAITING_PUMPSWAP') AND bot_id IN ({marks})", tuple(bots)
        ) as cur:
            busy = sorted(r[0] for r in await cur.fetchall())
        if busy:
            return f"wait until {', '.join(busy)} {'has' if len(busy) == 1 else 'have'} no open trades: a match starts with every competitor on a clean slate"
        now = time.time()
        hours = min(max(float(config.get("duration_h") or 2.0), 0.25), 72.0)
        cfg = {"bots": bots, "duration_h": hours, "stake_sol": min(max(float(config.get("stake_sol") or 0.5), 0.2), 5.0),
               "max_trade_sol": min(max(float(config.get("max_trade_sol") or 0.1), MIN_TRADE_SOL), 0.25),
               "think_every_s": min(max(float(config.get("think_every_s") or 45.0), 20.0), 600.0),
               "deep": bool(config.get("deep", True))}  # deep: the larger model (slower, tighter free limits), fast: the small one
        match_id = time.strftime("%m%d-%H%M", time.localtime(now)) + "-" + uuid.uuid4().hex[:4]
        # what a competitor changes about itself during the match stays in the match: its training rules come back at the end
        params_before = {b: await self._params(b) for b in bots}
        self.match = {"match_id": match_id, "status": "running", "started": now, "ends": now + hours * 3600, "config": cfg, "params_before": params_before}
        now_ms = int(now * 1000)
        self.competitors = {b: new_competitor(b, now_ms) for b in bots}
        self.journals = {b: load_journal(b) for b in bots}
        self.booked, self.position_methods, self.recent_events, self.paths, self.position_plans = set(), {}, [], {}, {}
        await self.svc.conn.execute("INSERT INTO arena_matches (match_id, started_ts, ends_ts, status, config_json) VALUES (?,?,?,?,?)",
                                    (match_id, now, self.match["ends"], "running", orjson.dumps(cfg).decode()))
        await self.svc.conn.commit()
        self._persist()
        self._reload_engine()
        await self._event(None, "start", 0.0, f"match {match_id} started: {', '.join(bots)} for {hours:g} h, {cfg['stake_sol']} SOL each, "
                                               f"at most {cfg['max_trade_sol']} SOL a trade. Helpers and training pause until it ends.")
        return f"match {match_id} started"

    async def stop(self, reason: str = "stopped from the app") -> str:
        if not self.active:
            return "no match is running"
        await self._finish(status="stopped", reason=reason)
        return "match stopped"

    def _reload_engine(self) -> None:
        from ipc.bus import MsgKind, publish

        publish(self.svc.bus.commands["trainer"], MsgKind.ACTION, {"action": "arena_reload", "ts": time.time()})

    def _persist(self) -> None:
        """The engine's view (stakes and refills) plus everything needed to resume after a restart."""
        if self.match is None:
            _write(MATCH_PATH, {"active": False})
            return
        cfg = self.match["config"]
        _write(MATCH_PATH, {"active": self.active, "match_id": self.match["match_id"], "started": self.match["started"], "ends": self.match["ends"],
                            "max_trade_sol": cfg["max_trade_sol"], "stake_sol": cfg["stake_sol"],
                            "bots": {b: {"since_ms": c["since_ms"]} for b, c in self.competitors.items()},
                            "state": {"competitors": self.competitors, "booked": sorted(self.booked), "position_methods": self.position_methods,
                                      "position_plans": self.position_plans,
                                      "config": cfg, "status": self.match["status"], "params_before": self.match.get("params_before") or {}}})

    def restore(self) -> None:
        """Resume a match that was running when the trainer restarted."""
        data = _read(MATCH_PATH, {})
        state = data.get("state") or {}
        if not data.get("active") or state.get("status") != "running":
            return
        self.match = {"match_id": data["match_id"], "status": "running", "started": float(data["started"]), "ends": float(data["ends"]),
                      "config": state.get("config") or {}, "params_before": state.get("params_before") or {}}
        self.competitors = state.get("competitors") or {}
        self.booked = set(state.get("booked") or [])
        self.position_methods = state.get("position_methods") or {}
        self.position_plans = state.get("position_plans") or {}
        self.journals = {b: load_journal(b) for b in self.competitors}
        logger.info("Arena: resumed match %s", data["match_id"])

    # ------------------------------------------------------------------ loop

    async def run(self) -> None:
        from brain.llm import AIRouter

        self.llm = AIRouter.from_settings(self.svc.settings)
        self.restore()
        while True:
            try:
                self._sample_curves(time.time())
                if self.active:
                    await self._tick()
                self._write_status()
            except Exception:
                logger.exception("Arena tick failed")
            await asyncio.sleep(2.0)

    async def _tick(self) -> None:
        now = time.time()
        if now >= self.match["ends"]:
            await self._close_out(now)
            return
        await self._book_closed_trades(now)
        await self._check_busts(now)
        cfg = self.match["config"]
        for i, bot_id in enumerate(ranking(self.competitors)):
            c = self.competitors[bot_id]
            stagger = i * 3.0
            every = min(cfg["think_every_s"], HOLDING_THINK_S) if c.get("open") else cfg["think_every_s"]
            if bot_id not in self.inflight and now - c["last_think"] >= every + stagger:
                c["last_think"] = now
                self.inflight.add(bot_id)
                self.jobs.start(self._think(bot_id))
        self._persist()

    async def _close_out(self, now: float) -> None:
        """The bell: sell every open position at the market, count those results, then settle the match."""
        await self._book_closed_trades(now)
        bots = list(self.competitors)
        marks = ",".join("?" * len(bots))
        async with self.svc.conn.execute(
            f"SELECT bot_id, mint_or_symbol FROM positions_ledger WHERE status IN ('OPEN', 'PARTIAL', 'AWAITING_PUMPSWAP') AND bot_id IN ({marks})", tuple(bots)
        ) as cur:
            still_open = await cur.fetchall()
        if not self.match.get("closing_since"):
            self.match["closing_since"] = now
            for bot_id, mint in still_open:
                self._send(bot_id, {"type": "sell", "mint": mint, "fraction": 1.0, "why": "the match is over"})
            if still_open:
                await self._event(None, "bell", 0.0, f"time is up: selling {len(still_open)} open position(s); their results count")
        if still_open and now - self.match["closing_since"] < CLOSING_WAIT_S:
            return
        await self._finish(status="finished", reason="time is up")

    async def _book_closed_trades(self, now: float) -> None:
        start_ms = int(self.match["started"] * 1000)
        bots = list(self.competitors)
        marks = ",".join("?" * len(bots))
        async with self.svc.conn.execute(
            f"SELECT position_id, bot_id, mint_or_symbol, entry_spend_lamports, net_realized_pnl_lamports, exit_reason FROM positions_ledger "
            f"WHERE closed_ts_ms IS NOT NULL AND closed_ts_ms >= ? AND status != 'REVERTED_ENTRY' AND bot_id IN ({marks})", (start_ms, *bots)
        ) as cur:
            rows = await cur.fetchall()
        for pid, bot_id, mint, spend, net, reason in rows:
            if pid in self.booked:
                continue
            self.booked.add(pid)
            c = self.competitors[bot_id]
            net_sol, roi = int(net or 0) / 1e9, 100.0 * int(net or 0) / max(1, int(spend or 1))
            method = self.position_methods.pop(f"{bot_id}|{mint}", "unnamed")
            self.paths.pop(f"{bot_id}|{mint}", None)
            self.position_plans.pop(f"{bot_id}|{mint}", None)
            for kind, points, detail in score_trade(c, net_sol, roi, now):
                await self._event(bot_id, kind, points, detail)
            await self._event(bot_id, "trade", net_sol, f"{self._name(mint)} closed {roi:+.0f}% ({net_sol:+.4f} SOL, {reason}) testing '{method}'")
            journal = self.journals[bot_id]
            journal["outcomes"].append({"ts": now, "coin": self._name(mint), "method": method, "roi_pct": round(roi, 1), "net_sol": round(net_sol, 4), "exit": reason})
            if book_method(c, method, net_sol):
                await self._prove(bot_id, method)
            jm = journal["methods"].setdefault(method, {})
            jm.update({k: c["methods"][method][k] for k in ("trades", "wins", "net_sol")})
            save_journal(bot_id, journal)

    async def _check_busts(self, now: float) -> None:
        stake = float(self.match["config"]["stake_sol"])
        for bot_id, c in self.competitors.items():
            async with self.svc.conn.execute(
                "SELECT COALESCE(SUM(net_realized_pnl_lamports), 0) FROM positions_ledger WHERE bot_id = ? AND closed_ts_ms >= ? AND status != 'REVERTED_ENTRY'",
                (bot_id, int(c["since_ms"]))
            ) as cur:
                realized = int((await cur.fetchone())[0] or 0) / 1e9
            async with self.svc.conn.execute(
                "SELECT COALESCE(SUM(entry_spend_lamports), 0), COUNT(*) FROM positions_ledger WHERE bot_id = ? AND status IN ('OPEN', 'PARTIAL', 'AWAITING_PUMPSWAP')", (bot_id,)
            ) as cur:
                committed_l, open_n = await cur.fetchone()
            c["stake_left"] = round(stake + realized - int(committed_l or 0) / 1e9, 4)
            c["open"] = int(open_n or 0)
            if c["stake_left"] < MIN_TRADE_SOL and not c["open"]:
                kind, points, detail = bust(c, int(now * 1000))
                await self._event(bot_id, kind, points, detail)
                self._persist()
                self._reload_engine()

    async def _prove(self, bot_id: str, method: str) -> None:
        c = self.competitors[bot_id]
        m = c["methods"][method]
        c["score"] += METHOD_PROVEN_BONUS
        c["rewards"] += METHOD_PROVEN_BONUS
        description = (self.journals[bot_id]["methods"].get(method) or {}).get("description", "") or m.get("description", "")
        shared = load_shared()
        shared["methods"] = [x for x in shared["methods"] if not (x.get("name") == method and x.get("by") == bot_id)] + [{
            "name": method, "by": bot_id, "match": self.match["match_id"], "description": description, "trades": m["trades"], "wins": m["wins"],
            "net_sol": round(m["net_sol"], 4), "proven_ts": time.time()}]
        _write(SHARED_MEMORY_PATH, shared)
        write_vault_note(shared)
        await self._event(bot_id, "reward", METHOD_PROVEN_BONUS, f"method '{method}' proved itself ({m['trades']} trades, {m['net_sol']:+.4f} SOL): written to the shared memory")

    # ------------------------------------------------------------------ one decision

    async def _think(self, bot_id: str) -> None:
        try:
            await self._think_inner(bot_id)
        except Exception:
            logger.exception("Arena: %s could not think", bot_id)
        finally:
            self.inflight.discard(bot_id)

    async def _think_inner(self, bot_id: str) -> None:
        if not self.active or self.llm is None:
            return
        c = self.competitors[bot_id]
        cfg = self.match["config"]
        now = time.time()
        candidates, market = self._market()
        holding, positions = await self._positions(bot_id)
        if not candidates and not holding:
            return
        params = await self._params(bot_id)
        rules = RULES_TEXT.format(bot_id=bot_id, min_trades=METHOD_MIN_TRADES, min_net=METHOD_MIN_NET_SOL, cap=cfg["max_trade_sol"], min_trade=MIN_TRADE_SOL,
                                  max_open=MAX_OPEN, skills=_skills(params), holding_think=HOLDING_THINK_S)
        prompt = build_prompt(c, rules_text=rules, standing=self._standing(bot_id, now), journal=self._journal_text(bot_id),
                              shared=self._shared_text(), positions=positions, market=market, time_left_min=(self.match["ends"] - now) / 60)
        started = time.monotonic()
        answer = await self.llm.generate_json(prompt, max_tokens=1400, smart=True, order=("groq",)) if cfg.get("deep", True) else None
        if answer is None:
            answer = await self.llm.generate_json(prompt, max_tokens=1400, order=ARENA_AI_ORDER)
        model = getattr(self.llm, "model", "")  # read at once: the other competitors' calls change it
        tokens = int(getattr(self.llm, "last_tokens", 0) or 0)
        if not self.active:
            return
        if not answer:
            await self._store_thought(bot_id, "(no answer: every AI provider failed or was rate-limited; nothing was traded)", [], [], {"latency_ms": int((time.monotonic() - started) * 1000)})
            return
        timeout = time.time() < c["timeout_until"]
        orders, refused = validate_actions(answer.get("actions"), candidates=candidates, holding=holding, cap_sol=cfg["max_trade_sol"],
                                           open_count=len(holding), timeout=timeout)
        journal = self.journals[bot_id]
        for m in answer.get("methods") if isinstance(answer.get("methods"), list) else []:
            if isinstance(m, dict) and m.get("name"):
                jm = journal["methods"].setdefault(str(m["name"])[:60], {"trades": 0, "wins": 0, "net_sol": 0.0})
                jm["description"] = str(m.get("description") or jm.get("description") or "")[:300]
        exits = await self._set_exits(bot_id, params, answer.get("set_exits"))
        for o in orders:
            if o["type"] == "plan":
                self.position_plans[f"{bot_id}|{o['mint']}"] = o["exit_plan"]
                continue
            self._send(bot_id, o)
            if o["type"] == "buy":
                self.position_methods[f"{bot_id}|{o['mint']}"] = o["method"]
                if o.get("exit_plan"):
                    self.position_plans[f"{bot_id}|{o['mint']}"] = o["exit_plan"]
                jm = journal["methods"].setdefault(o["method"], {"trades": 0, "wins": 0, "net_sol": 0.0})
                if not jm.get("description"):  # a method the AI never described: its first buy says what it is (entry and exit)
                    jm["description"] = (o.get("why") or "")[:200] + (f" Exit: {o['exit_plan']}" if o.get("exit_plan") else "")
        c["decisions"] += 1
        thinking = str(answer.get("thinking") or "").strip() or "(the AI gave no reasoning)"
        journal["notes"].append({"ts": time.time(), "text": thinking[:600]})
        save_journal(bot_id, journal)
        await self._store_thought(bot_id, thinking, orders, refused, {"latency_ms": int((time.monotonic() - started) * 1000), "candidates": len(candidates),
                                                                      "holding": len(holding), "exits_changed": exits, "tokens": tokens}, model=model)

    def _send(self, bot_id: str, order: Mapping[str, Any]) -> None:
        from ipc.bus import MsgKind, publish

        body = {"action": f"arena_{order['type']}", "bot_id": bot_id, "mint": order["mint"], "ts": time.time(),
                "reason": f"arena: {order.get('method') or ''} {order.get('why') or ''}"[:150]}
        if order["type"] == "buy":
            body["size_sol"] = order["size_sol"]
        else:
            body["fraction"] = order["fraction"]
        publish(self.svc.bus.commands["trainer"], MsgKind.ACTION, body)

    async def _set_exits(self, bot_id: str, params: dict[str, Any], wanted: Any) -> dict[str, Any]:
        from strategies.params import clamp_params

        if not isinstance(wanted, dict):
            return {}
        changes = {}
        for key, value in wanted.items():
            if key in EXIT_KEYS:
                with contextlib.suppress(TypeError, ValueError):
                    changes[key] = float(value)
        if not changes:
            return {}
        new = clamp_params("final_stretch", {**params, **changes})
        applied = {k: new[k] for k in changes if new.get(k) != params.get(k)}
        if applied:
            await self.svc.conn.execute("UPDATE bot_genomes SET params_json = ?, updated_ts = ? WHERE bot_id = ?", (orjson.dumps(new).decode(), int(time.time()), bot_id))
            await self.svc.conn.commit()
            self.svc._announce_genomes(f"arena: {bot_id} changed its exits")
        return applied

    # ------------------------------------------------------------------ what the competitor sees

    def _sample_curves(self, now: float) -> None:
        """Every HISTORY_EVERY_S: each active coin's curve %, kept HISTORY_KEEP_S."""
        if now - self._last_sample < HISTORY_EVERY_S:
            return
        self._last_sample = now
        from ipc.shm_ring import STATE_MIGRATED, STATE_TRADE_DATA

        seen = set()
        for r in self.svc.bus.table.iter_live():
            flags = int(r["flags"])
            progress = float(r["progress_pct"])
            if not flags & STATE_TRADE_DATA or flags & STATE_MIGRATED or progress < 20.0:
                continue
            mint = bytes(r["mint"])
            seen.add(mint)
            h = self.history.setdefault(mint, deque())
            h.append((now, progress))
            while h and now - h[0][0] > HISTORY_KEEP_S:
                h.popleft()
        for mint in [m for m, h in self.history.items() if m not in seen and (not h or now - h[-1][0] > HISTORY_KEEP_S)]:
            del self.history[mint]

    def _market(self) -> tuple[dict[str, str], str]:
        from solders.pubkey import Pubkey

        from ipc.shm_ring import STATE_MIGRATED, STATE_TRADE_DATA

        now_ns = time.time_ns()
        rows = []
        for r in self.svc.bus.table.iter_live():
            flags = int(r["flags"])
            progress = float(r["progress_pct"])
            if not flags & STATE_TRADE_DATA or flags & STATE_MIGRATED or not 40.0 <= progress <= 98.5:
                continue
            if float(r["observed_s"]) < 20 or now_ns - int(r["last_trade_ns"]) > 120e9:
                continue
            rows.append(r)
        rows.sort(key=lambda r: -(float(r["buy_sol"][2]) + float(r["sell_sol"][2]) + 0.05 * int(r["unique_buyers_60s"])))
        candidates, lines = {}, []
        for i, r in enumerate(rows[:10], start=1):
            mint = str(Pubkey.from_bytes(bytes(r["mint"])))
            cid = f"c{i}"
            candidates[cid] = mint
            rec = {name: (r[name].tolist() if hasattr(r[name], "tolist") else r[name]) for name in r.dtype.names if name != "mint"}
            rec["symbol"] = self._name(mint)
            rec["worst_dev"] = self._worst_dev(mint)
            samples = self.history.get(bytes(r["mint"]))
            if samples:
                rec["curve_ago"], rec["curve_high"] = curve_story(list(samples), time.time())
            lines.append(describe_coin(cid, rec))
        return candidates, "\n".join(lines) or "No coin on the curve is active right now."

    async def _positions(self, bot_id: str) -> tuple[dict[str, str], str]:
        async with self.svc.conn.execute(
            "SELECT mint_or_symbol, entry_progress, entry_spend_lamports, entry_signal_ts_ms, tokens_remaining FROM positions_ledger "
            "WHERE bot_id = ? AND status IN ('OPEN', 'PARTIAL', 'AWAITING_PUMPSWAP')", (bot_id,)
        ) as cur:
            rows = await cur.fetchall()
        live = {}
        with contextlib.suppress(Exception):
            from solders.pubkey import Pubkey

            for r in self.svc.bus.table.iter_live():
                live[str(Pubkey.from_bytes(bytes(r["mint"])))] = r
        holding, lines = {}, []
        for i, (mint, entry_prog, spend, ts_ms, tokens) in enumerate(rows, start=1):
            pid = f"p{i}"
            holding[pid] = mint
            r = live.get(mint)
            now_prog, value = None, None
            if r is not None and int(r["v_tok"]):
                now_prog = float(r["progress_pct"])
                value = int(tokens or 0) * int(r["v_sol"]) / int(r["v_tok"]) * 0.9875 / 1e9
            pnl = f"{100 * (value * 1e9 - int(spend)) / int(spend):+.0f}%" if value is not None and spend else "unknown (graduated or no data)"
            path = self.paths.setdefault(f"{bot_id}|{mint}", [round(float(entry_prog or 0), 1)])
            if now_prog is not None:
                path.append(round(now_prog, 1))
                del path[1:-7]
            lines.append(f"{pid} {self._name(mint)} | bought at {entry_prog or 0:.1f}% of the curve, now {f'{now_prog:.1f}' if now_prog is not None else '?'}% | "
                         f"curve at each look since: {' > '.join(f'{x:.1f}' for x in path)} (high {max(path):.1f}) | "
                         f"spent {int(spend) / 1e9:.3f} SOL | value now about {pnl} after costs | held {(time.time() * 1000 - int(ts_ms)) / 60000:.1f} min | "
                         f"testing '{self.position_methods.get(f'{bot_id}|{mint}', 'unnamed')}' | your exit plan: "
                         f"{self.position_plans.get(f'{bot_id}|{mint}') or 'none written'}")
        return holding, "\n".join(lines) or "None."

    async def _params(self, bot_id: str) -> dict[str, Any]:
        async with self.svc.conn.execute("SELECT params_json FROM bot_genomes WHERE bot_id = ?", (bot_id,)) as cur:
            row = await cur.fetchone()
        return orjson.loads(row[0]) if row else {}

    def _standing(self, bot_id: str, now: float) -> str:
        order = ranking(self.competitors)
        c = self.competitors[bot_id]
        lines = [f"Rank {order.index(bot_id) + 1} of {len(order)}. Score {c['score']:+.4f} (net {c['net_sol']:+.4f} SOL, rewards +{c['rewards']:.2f}, "
                 f"penalties -{c['penalties']:.2f}). {c['trades']} trades, {c['wins']} won. Streak: "
                 + (f"{c['streak']} wins" if c["streak"] > 0 else f"{-c['streak']} losses" if c["streak"] < 0 else "none")
                 + f". Stake left {c.get('stake_left', self.match['config']['stake_sol'])} SOL, busts {c['busts']}."]
        if c["timeout_until"] > now:
            lines.append(f"TIMEOUT: no buying for {int((c['timeout_until'] - now) // 60) + 1} more min (you may still sell).")
        lines.append("Leaderboard: " + "; ".join(f"{i + 1}. {b} {self.competitors[b]['score']:+.4f}" for i, b in enumerate(order)))
        return "\n".join(lines)

    def _journal_text(self, bot_id: str) -> str:
        j = self.journals[bot_id]
        methods = [f"- {name}: {m.get('description') or 'no description'} | {m.get('trades', 0)} trades, {m.get('wins', 0)} won, {m.get('net_sol', 0.0):+.4f} SOL"
                   for name, m in list(j["methods"].items())[-8:]]
        outcomes = [f"- {o['coin']}: {o['roi_pct']:+.0f}% ({o['exit']}) testing '{o['method']}'" for o in j["outcomes"][-6:]]
        started = float(self.match["started"]) if self.match else 0.0
        notes = [f"- {n['text'][:220]}" for n in j["notes"][-2:] if float(n.get("ts") or 0) >= started]
        return "\n".join(["Methods you are testing:", *(methods or ["- none yet"]), "Your last trades:", *(outcomes or ["- none yet"]),
                          "Your last thoughts:", *(notes or ["- none yet"])])

    def knowledge(self) -> dict[str, Any] | None:
        """The librarian's knowledge base (re-read when the file changes)."""
        from trainer import librarian

        try:
            mtime = librarian.KNOWLEDGE_PATH.stat().st_mtime
        except OSError:
            return None
        if mtime != self._knowledge[0]:
            self._knowledge = (mtime, librarian.load())
        return self._knowledge[1]

    def _shared_text(self) -> str:
        from trainer import librarian

        shared = load_shared()
        methods = [f"- {m['name']} (by {m['by']}): {m.get('description') or ''} | {m['trades']} trades, {m['net_sol']:+.4f} SOL" for m in shared["methods"][-8:]]
        return "\n".join(["Proven by competitors in earlier matches:", *(methods or ["- none yet"]), "What the team knows:", librarian.digest(self.knowledge())])

    def _name(self, mint: str) -> str:
        name = self._names.get(mint)
        if name is None:
            name = mint[:6]
            with contextlib.suppress(Exception):
                import sqlite3

                conn = sqlite3.connect(f"file:{Path(self.svc.settings.db_path).as_posix()}?mode=ro", uri=True, timeout=5)
                row = conn.execute("SELECT symbol, creator_address FROM token_audit_cache WHERE mint_address = ?", (mint,)).fetchone()
                conn.close()
                if row and row[0]:
                    name = f"{row[0]} ({mint[:4]})"
                if row and row[1]:
                    self._creator_of[mint] = str(row[1])
            self._names[mint] = name
        return name

    def _worst_dev(self, mint: str) -> dict[str, Any] | None:
        """The librarian's record of this coin's creator, if it is on the worst-devs list."""
        creator = self._creator_of.get(mint)
        k = self.knowledge()
        if not creator or not k:
            return None
        return next((w for w in k.get("worst_devs") or [] if w.get("creator") == creator), None)

    # ------------------------------------------------------------------ records

    async def _store_thought(self, bot_id: str, thinking: str, orders: list[dict[str, Any]], refused: list[str], context: Mapping[str, Any],
                             model: str = "") -> None:
        await self.svc.conn.execute(
            "INSERT INTO arena_thoughts (match_id, bot_id, ts, model, thinking, actions_json, context_json) VALUES (?,?,?,?,?,?,?)",
            (self.match["match_id"], bot_id, time.time(), model or "", thinking,
             orjson.dumps({"orders": [{k: v for k, v in o.items() if k != "mint"} | {"mint": o["mint"][:8]} for o in orders], "refused": refused}).decode(),
             orjson.dumps(dict(context)).decode()))
        await self.svc.conn.commit()

    async def _event(self, bot_id: str | None, kind: str, points: float, detail: str) -> None:
        if self.match is None:
            return
        ev = {"ts": time.time(), "bot_id": bot_id, "kind": kind, "points": round(points, 4), "detail": detail}
        self.recent_events = (self.recent_events + [ev])[-60:]
        await self.svc.conn.execute("INSERT INTO arena_events (match_id, bot_id, ts, kind, points, detail) VALUES (?,?,?,?,?,?)",
                                    (self.match["match_id"], bot_id, ev["ts"], kind, points, detail))
        await self.svc.conn.commit()
        logger.info("ARENA %s %s %+.4f %s", bot_id or "-", kind, points, detail)

    async def _write_report(self, ranking_rows: list[Mapping[str, Any]]) -> None:
        mid = self.match["match_id"]
        async with self.svc.conn.execute("SELECT ts, bot_id, kind, points, detail FROM arena_events WHERE match_id = ? ORDER BY ts", (mid,)) as cur:
            events = await cur.fetchall()
        async with self.svc.conn.execute("SELECT ts, bot_id, model, thinking, actions_json FROM arena_thoughts WHERE match_id = ? ORDER BY ts", (mid,)) as cur:
            thoughts = await cur.fetchall()
        text = match_report(self.match, ranking_rows, events, thoughts)
        COMPETE_DIR.mkdir(parents=True, exist_ok=True)
        (COMPETE_DIR / f"Match {mid}.md").write_text(text, encoding="utf-8")

    def _write_status(self) -> None:
        from ipc.status_file import write_status

        if self.match is None:
            write_status("arena", {"active": False})
            return
        now = time.time()
        rows = []
        for rank, b in enumerate(ranking(self.competitors), start=1):
            c = self.competitors[b]
            rows.append({"rank": rank, "bot_id": b, "score": round(c["score"], 4), "net_sol": round(c["net_sol"], 4), "trades": c["trades"], "wins": c["wins"],
                         "streak": c["streak"], "busts": c["busts"], "stake_left": c.get("stake_left"), "open": c.get("open", 0), "decisions": c["decisions"],
                         "rewards": round(c["rewards"], 4), "penalties": round(c["penalties"], 4), "thinking": b in self.inflight,
                         "timeout_min": max(0, int((c["timeout_until"] - now) // 60) + 1) if c["timeout_until"] > now else 0,
                         "methods": [{"name": n, **m} for n, m in c["methods"].items()]})
        write_status("arena", {"active": self.active, "match_id": self.match["match_id"], "status": self.match["status"], "started": self.match["started"],
                               "ends": self.match["ends"], "config": self.match["config"], "leaderboard": rows, "events": self.recent_events[-40:][::-1]})

    async def _finish(self, *, status: str, reason: str) -> None:
        order = ranking(self.competitors)
        result = {"ranking": [{"bot_id": b, **{k: self.competitors[b][k] for k in ("score", "net_sol", "trades", "wins", "busts", "rewards", "penalties")}}
                              for b in order], "reason": reason}
        if status == "finished" and order:
            winner, last = order[0], order[-1]
            shared = load_shared()
            w = self.competitors[winner]
            shared["champions"] = (shared["champions"] + [{"match": self.match["match_id"], "bot_id": winner, "score": round(w["score"], 4),
                                                           "net_sol": round(w["net_sol"], 4)}])[-20:]
            _write(SHARED_MEMORY_PATH, shared)
            write_vault_note(shared)
            params = await self._params(winner)
            seeds = _read(SEEDS_PATH, [])
            seeds = (seeds + [{"by": winner, "match": self.match["match_id"], "exits": {k: params[k] for k in EXIT_KEYS if k in params}}])[-10:]
            _write(SEEDS_PATH, seeds)
            await self._event(winner, "champion", 0.0, f"{winner} won the match (score {w['score']:+.4f}): its proven methods stay in the shared memory "
                                                        "and its exit settings become a lesson every training bot tries")
            if last != winner:
                save_journal(last, {"methods": {}, "notes": [], "outcomes": [], "matches": []})
                await self._event(last, "punished", 0.0, f"{last} finished last: its private journal is erased")
            for b in order:
                j = load_journal(b)
                j["matches"] = (j.get("matches") or []) + [{"match": self.match["match_id"], "rank": order.index(b) + 1, "score": round(self.competitors[b]["score"], 4)}]
                save_journal(b, j)
        restored = []
        for b, before in (self.match.get("params_before") or {}).items():
            if before and before != await self._params(b):
                await self.svc.conn.execute("UPDATE bot_genomes SET params_json = ?, updated_ts = ? WHERE bot_id = ?", (orjson.dumps(before).decode(), int(time.time()), b))
                restored.append(b)
        if restored:
            await self.svc.conn.commit()
            self.svc._announce_genomes("arena: training rules restored after the match")
            await self._event(None, "restored", 0.0, f"training rules restored for {', '.join(restored)} (match-only changes stay in the match)")
        self.match["status"] = status
        await self.svc.conn.execute("UPDATE arena_matches SET ended_ts = ?, status = ?, result_json = ? WHERE match_id = ?",
                                    (time.time(), status, orjson.dumps(result).decode(), self.match["match_id"]))
        await self.svc.conn.commit()
        await self._event(None, "end", 0.0, f"match {self.match['match_id']} {status} ({reason}). Training and helpers resume.")
        try:
            await self._write_report(result["ranking"])
        except Exception:
            logger.exception("Arena: the match transcript could not be written")
        _write(MATCH_PATH, {"active": False, "match_id": self.match["match_id"]})
        self._reload_engine()
        self._write_status()
        self.jobs.start(self._after_match(self.match["match_id"]))

    async def _after_match(self, match_id: str) -> None:
        """When a match is over every model retrains and recalibrates: a routine training session (replay, dump-risk model, rule
        search with the champion's lessons, entry models), a fresh market reading and the rug model. Each refit is kept only if it
        is not worse than the model it would replace."""
        await asyncio.sleep(5)
        try:
            self.svc.training.request("routine", None, f"compete match {match_id} is over: retrain and recalibrate every model and try the champion's lessons")
        except Exception:
            logger.exception("Arena: could not queue the post-match training")
        notes = []
        try:
            from ipc.status_file import write_status
            from trainer import regime

            market = await self.svc.training._in_pool(regime.job_live, str(self.svc.settings.db_path))
            write_status("regime", market)
            notes.append(f"market reading {market.get('label')}")
        except Exception:
            logger.exception("Arena: the post-match market reading failed")
        try:
            notes.append(await self.svc.refit_rug_model())
        except Exception:
            logger.exception("Arena: the post-match rug-model refit failed")
        if self.match is not None and self.match.get("match_id") == match_id:  # (a new match may have started meanwhile)
            await self._event(None, "retrain", 0.0, "every model retrains after the match (a refit is kept only if it is not worse): "
                                                     + "; ".join(notes) + "; training session queued")


def _skills(params: Mapping[str, Any]) -> str:
    """The rules a bot trained with, in words. In a match they are habits only: nothing applies them automatically."""
    def g(key: str) -> float | None:
        v = params.get(key)
        return float(v) if isinstance(v, (int, float)) and v == v else None

    out = []
    lo, hi = g("entry_progress_min"), g("entry_progress_max")
    if lo is not None and hi is not None:
        out.append(f"bought between {lo:.0f}% and {hi:.0f}% of the curve")
    if (v := g("min_observed_s")) is not None and v > 0:
        out.append(f"watched a coin {v:.0f} s before buying")
    if (v := g("min_net_inflow_30s_sol")) is not None:
        out.append(f"wanted net buying of {v:+.1f} SOL or more over 30 s")
    if (v := g("max_net_inflow_30s_sol")) is not None:
        out.append(f"skipped rushes of more than {v:.0f} SOL net buying in 30 s")
    if (v := g("min_buy_sell_ratio_30s")) is not None:
        out.append(f"wanted a buy/sell ratio of {v:.1f}+ over 30 s")
    if (v := g("min_unique_buyers_60s")) is not None:
        out.append(f"wanted {v:.0f}+ distinct buyers in 60 s")
    if (v := g("stop_loss_pct")) is not None:
        out.append(f"sold at a {v:.0f}% loss")
    if (v := g("trailing_stop_pct")) is not None:
        out.append(f"sold after a {v:.0f}% drop from the peak")
    s, gain = g("stagnation_s"), g("stagnation_min_gain")
    if s is not None and gain is not None:
        out.append(f"sold a coin that rose less than {gain:.1f} points of curve in {s:.0f} s")
    if (v := g("reflex_sell_pct_supply")) is not None:
        out.append(f"sold at once when one wallet dumped {v:.1f}%+ of the supply")
    at, frac = g("partial_exit_progress"), g("partial_exit_fraction")
    if at is not None and frac is not None:
        out.append(f"sold {100 * frac:.0f}% at {at:.1f}% of the curve")
    if (v := g("max_hold_s")) is not None:
        out.append(f"sold after {v / 60:.0f} min at most")
    if (v := g("tp_initials_at_pct")) is not None and v > 0:
        out.append(f"took its stake back out at +{v:.0f}%")
    if (v := g("post_grad_hold_s")) is not None:
        out.append(f"held {v:.0f} s after graduation")
    return "; ".join(out) or "none"
