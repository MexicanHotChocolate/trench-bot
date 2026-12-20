"""Social leads and their track record: which sources call coins that go anywhere?

Memecoins are pushed on social feeds, so a mention is a lead to look at, never a reason to buy. The bot
does three things with it:
1. Every first mention of a coin by a source becomes a lead (``social_leads``): when, where on its curve the coin
   was, and the post. The brain also asks the market to watch the coin closely, so its trades are recorded.
2. Two hours later (or when the coin graduates) the lead is labelled from what the coin really did after the post:
   graduated (and the price rose 20%+ after the post), pumped (price x1.5), dumped (price x0.5 before any pump), flat,
   late (already graduated or a full curve when posted, or graduated with no curve trades recorded after the post despite
   the close watch: counts against the source) or unknown (no trades recorded, not graduated).
3. Each source gets a track record and a score: hits (graduated or pumped) over labelled leads, pulled towards a
   neutral 25% until it has history. The brain stops following proven spam sources and puts good ones first; the
   scouts can demand a minimum score; the app and memory/Social.md show the table.

Sources: ``dexscreener:...`` (promotions) and ``tg:<chat title>`` (the Telegram API listener).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import aiosqlite

from brain.social import SOCIAL_DIR, extract_mints
from math_engine.bonding_curve import CurveState, progress_pct, spot_price_lamports_per_token

SCORES_PATH = SOCIAL_DIR / "source_scores.json"
LABEL_AFTER_S = 2 * 3600
MIN_GRADUATION_GAIN = 1.2  # a graduation counts as a hit only if the price rose 20%+ after the post
PRIOR_HITS, PRIOR_N = 1.0, 4.0  # a new source starts at 25% and needs history to move far
SUPPLY = 1_000_000_000_000_000
_TG_TITLE = re.compile(r"\s\[chat\]|\s\d{1,2}:\d{2}\s?(?:AM|PM)?\b|\s(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\b|\s(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s\d")


def source_key(site: str, author: str, text: str) -> str:
    site = (site or "").lower()
    if site.startswith("tg:"):
        return site[:60]  # the Telegram API listener already names the chat
    if site == "telegram":
        title = _TG_TITLE.split(text or "", maxsplit=1)[0].strip()[:40]
        return f"tg:{title or 'unknown chat'}"
    handle = (author or "").strip().lstrip("@").lower()
    return f"{site}:@{handle}" if handle else f"{site}:feed"


def _state(row: Any) -> CurveState:
    v_sol, v_tok, real_sol, real_tok = (int(x) for x in row)
    return CurveState(v_tok, v_sol, real_tok, real_sol, SUPPLY, complete=real_tok <= 0)


async def ingest(conn: aiosqlite.Connection, offsets: dict[str, int]) -> int:
    """Read posts appended to data/social/*.jsonl since the last call and record each coin's first mention per source."""
    added = 0
    for path in sorted(SOCIAL_DIR.glob("*.jsonl")):
        try:
            size = path.stat().st_size
        except OSError:
            continue
        start = offsets.get(path.name, 0)
        if start > size:
            start = 0  # rotated
        if start == size:
            continue
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            fh.seek(start)
            lines = fh.readlines()
            offsets[path.name] = fh.tell()
        for line in lines:
            try:
                post = json.loads(line)
            except ValueError:
                continue
            text = str(post.get("text") or "")
            key = source_key(str(post.get("source") or path.stem), str(post.get("author") or ""), text)
            ts = float(post.get("ts") or time.time())
            for mint in extract_mints(text):
                if not mint.endswith("pump"):
                    async with conn.execute("SELECT 1 FROM token_audit_cache WHERE mint_address = ?", (mint,)) as cur:
                        if await cur.fetchone() is None:
                            continue  # not a pump.fun coin the bot knows: other chains, wallets, old tokens
                cur = await conn.execute(
                    "INSERT OR IGNORE INTO social_leads (mint, source_key, site, author, ts, text) VALUES (?, ?, ?, ?, ?, ?)",
                    (mint, key, path.stem, str(post.get("author") or "")[:60], ts, text[:400]),
                )
                added += cur.rowcount or 0
    if added:
        await conn.commit()
    return added


async def label(conn: aiosqlite.Connection, now: float | None = None) -> int:
    """Label leads whose coin has had two hours (or graduated) from the trades recorded after the post."""
    now = now or time.time()
    async with conn.execute("SELECT lead_id, mint, ts FROM social_leads WHERE outcome IS NULL ORDER BY ts LIMIT 400") as cur:
        pending = await cur.fetchall()
    done = 0
    for lead_id, mint, ts in pending:
        ts = float(ts)
        async with conn.execute("SELECT graduated_to_dex, graduation_ts FROM token_audit_cache WHERE mint_address = ?", (mint,)) as cur:
            audit = await cur.fetchone()
        grad_ts = float(audit[1]) if audit and audit[0] and audit[1] else None
        if grad_ts is not None and grad_ts <= ts:
            # the coin had already graduated when it was posted: a late caller, never a hit
            await conn.execute("UPDATE social_leads SET outcome = 'late', progress_at = 100.0, labelled_ts = ? WHERE lead_id = ?", (now, lead_id))
            done += 1
            continue
        graduated = grad_ts is not None and ts < grad_ts <= ts + LABEL_AFTER_S
        if now - ts < LABEL_AFTER_S and not graduated:
            continue
        async with conn.execute("SELECT v_sol, v_tok, real_sol, real_tok FROM trades WHERE mint = ? AND ts <= ? ORDER BY ts DESC LIMIT 1",
                                (mint, int(ts))) as cur:
            before = await cur.fetchone()
        async with conn.execute("SELECT v_sol, v_tok, real_sol, real_tok FROM trades WHERE mint = ? AND ts > ? AND ts <= ? ORDER BY ts",
                                (mint, int(ts), int(ts + LABEL_AFTER_S))) as cur:
            after = await cur.fetchall()
        start = before or (after[0] if after else None)
        if start is None:
            # A lead puts the coin on close watch, so a coin still on its curve would have recorded trades. None recorded and
            # graduated by now: it had already left the curve when posted (a late call). Not graduated: nothing to judge.
            outcome, progress, gain, low = ("late" if audit and audit[0] else "unknown"), (100.0 if audit and audit[0] else None), None, None
        else:
            s0 = _state(start)
            p0 = spot_price_lamports_per_token(s0)
            progress = progress_pct(s0)
            prices = [spot_price_lamports_per_token(_state(r)) for r in after] or [p0]
            high, low_price = max(prices), min(prices)
            gain, low = (high / p0 if p0 else None), (low_price / p0 if p0 else None)
            first_pump = next((i for i, p in enumerate(prices) if p >= 1.5 * p0), None)
            first_dump = next((i for i, p in enumerate(prices) if p <= 0.5 * p0), None)
            if progress >= 99.0:
                outcome = "late"  # posted when the curve was already full: nothing left to catch
            elif (graduated or any(int(r[3]) <= 0 for r in after)) and (gain or 0.0) >= MIN_GRADUATION_GAIN:
                outcome = "graduated"
            elif graduated or any(int(r[3]) <= 0 for r in after):
                outcome = "flat"  # graduated, but too close to the post for a bot to gain much
            elif first_pump is not None and (first_dump is None or first_pump < first_dump):
                outcome = "pumped"
            elif first_dump is not None:
                outcome = "dumped"
            else:
                outcome = "flat"
        await conn.execute("UPDATE social_leads SET outcome = ?, progress_at = ?, best_gain = ?, worst_drop = ?, labelled_ts = ? WHERE lead_id = ?",
                           (outcome, progress, gain, low, now, lead_id))
        done += 1
    if done:
        await conn.commit()
    return done


async def source_stats(conn: aiosqlite.Connection) -> list[dict[str, Any]]:
    async with conn.execute(
        """SELECT source_key, COUNT(*), SUM(outcome IS NOT NULL AND outcome != 'unknown'), SUM(outcome = 'graduated'), SUM(outcome = 'pumped'),
                  SUM(outcome = 'dumped'), MAX(ts) FROM social_leads GROUP BY source_key"""
    ) as cur:
        rows = await cur.fetchall()
    out = []
    for key, n, labelled, grads, pumps, dumps, last in rows:
        labelled, grads, pumps, dumps = int(labelled or 0), int(grads or 0), int(pumps or 0), int(dumps or 0)
        score = (grads + pumps + PRIOR_HITS) / (labelled + PRIOR_N)
        out.append({"source": key, "leads": int(n), "labelled": labelled, "graduated": grads, "pumped": pumps, "dumped": dumps,
                    "score": round(score, 3), "last_ts": float(last or 0.0)})
    out.sort(key=lambda r: (-r["score"], -r["labelled"]))
    return out


def write_scores(stats: list[dict[str, Any]], path: Path = SCORES_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({r["source"]: {k: r[k] for k in ("score", "labelled", "graduated", "pumped", "dumped")} for r in stats}), encoding="utf-8")
    tmp.replace(path)


def read_scores(path: Path = SCORES_PATH) -> dict[str, dict[str, Any]]:
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}


def is_spam(entry: dict[str, Any] | None) -> bool:
    """A source with a real history and almost no hits: its posts stop becoming leads."""
    return bool(entry) and int(entry.get("labelled", 0)) >= 6 and float(entry.get("score", 1.0)) < 0.12
