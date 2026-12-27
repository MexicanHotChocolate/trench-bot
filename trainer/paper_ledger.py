"""The paper wallet's bookkeeping between training sessions: wallet epochs and each bot's portion resets.

Paper mode only. The trainer is the only writer (it resets a portion or the wallet after a training session); the
engine and the desktop app read it. Trades themselves stay in the ledger forever, so training, lessons and the live
gate always see the full history; an epoch only moves the zero line of the paper money.

    {"wallet": {"epoch": 3, "since_ms": 1795..., "start_sol": 1.0, "training": false, "reason": "..."},
     "bots":   {"Bot_03": {"since_ms": 1795..., "resets": 2, "training": false,
                           "benched": {"since_ms": 1795..., "reason": "..."}}}}   # sitting out (trainer/training.py bench)
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from config import DATA_DIR
from luck.engine import BETS, PROOF, follow

PAPER_LEDGER = DATA_DIR / "paper_ledger.json"


def read_paper_ledger(path: Path = PAPER_LEDGER) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    wallet = data.get("wallet") or {}
    wallet.setdefault("epoch", 1)
    wallet.setdefault("since_ms", 0)
    wallet.setdefault("start_sol", 1.0)
    return {"wallet": wallet, "bots": data.get("bots") or {}}


def write_paper_ledger(ledger: dict[str, Any], path: Path = PAPER_LEDGER) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(ledger, indent=1), encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    tmp.unlink(missing_ok=True)


def reset_bot_portion(bot_id: str, reason: str) -> dict[str, Any]:
    ledger = read_paper_ledger()
    entry = ledger["bots"].get(bot_id) or {}
    entry.update({"since_ms": int(time.time() * 1000), "resets": int(entry.get("resets", 0)) + 1, "trainings": int(entry.get("trainings", 0)) + 1,
                  "training": False, "last_reason": reason[:200]})
    entry.pop("benched", None)  # a fresh portion means the bot trades again
    ledger["bots"][bot_id] = entry
    write_paper_ledger(ledger)
    return ledger


def start_wallet_epoch(start_sol: float, reason: str, bots: list[str] | None = None) -> dict[str, Any]:
    ledger = read_paper_ledger()
    now = int(time.time() * 1000)
    for bot_id in bots or []:
        ledger["bots"].setdefault(bot_id, {})
    ledger["wallet"] = {"epoch": int(ledger["wallet"].get("epoch", 1)) + 1, "since_ms": now, "start_sol": float(start_sol),
                        "training": False, "reason": reason[:200]}
    for bot_id, entry in ledger["bots"].items():
        entry.update({"since_ms": now, "training": False, "trainings": int(entry.get("trainings", 0)) + (1 if bots is None or bot_id in bots else 0)})
    write_paper_ledger(ledger)
    return ledger


def set_benched(bot_id: str, reason: str | None, path: Path = PAPER_LEDGER, *, kind: str = "replay") -> None:
    """Bench a bot (no new entries: its rules lose on the newest coins, or it drained the wallet live) or, with ``reason`` None,
    clear the bench. A wallet round does not clear it; ``reset_bot_portion`` does. ``kind`` 'drainer' is only lifted by
    replacement (evolution) or a full retrain you start, never by the replay alone."""
    ledger = read_paper_ledger(path)
    entry = ledger["bots"].setdefault(bot_id, {})
    if reason:
        entry["benched"] = {"since_ms": int(time.time() * 1000), "reason": reason[:200], "kind": kind}
        entry["training"] = False
    else:
        entry.pop("benched", None)
    write_paper_ledger(ledger, path)


# Money follows results (2026-11-19): each bot's share of the paper wallet comes from its own live record of training trades
# (compete-match trades excluded) over the last RECORD_HOURS. A drainer sits out and is replaced at the next evolution.
RECORD_HOURS = 72.0
TIER_STAKES = {"star": 0.40, "normal": 0.25, "weak": 0.15}


def stake_tier(trades: int, net_sol: float, profit_factor: float | None) -> str:
    """'star' | 'normal' | 'weak' | 'drainer' from a bot's live record."""
    pf = profit_factor if profit_factor is not None else (math.inf if net_sol > 0 else 0.0)
    if trades >= 15 and net_sol <= -0.15 and pf < 0.7:
        return "drainer"
    if trades >= 10 and net_sol > 0.03 and pf >= 1.2:
        return "star"
    if trades >= 10 and net_sol < 0 and pf < 0.8:
        return "weak"
    return "normal"


# Prove it first: the 1,847 published trades lost 6.33 SOL, and past winners were no better than the rest afterwards. A bot therefore bets
# UNPROVEN_SHARE of the normal size until its record with its current rules is a profit that luck can't explain. The same trades would have
# lost 1.27 SOL that way, and no bot would have been let through.
#
# The first version (until 2026-12-25) asked for 50 trades and a t-value of 2, and looked after every trade. Whoever looks often enough gets
# lucky: of 20 bots without any edge, at least one was "proven" within 300 trades in two of three cases (python -m tools.proof_report).
# Now a few gamblers follow the bot. Each starts with an equal part of 1 and bets a fixed share of what they have on every trade. If the bot has no
# edge, their money can't be expected to grow, whatever the results look like, and by Ville's inequality the chance that it EVER gets to
# PROOF_MONEY is at most 1 in PROOF_MONEY, however often one looks.
UNPROVEN_SHARE = 0.2
PROOF_BETS, PROOF_MONEY = BETS, PROOF
PROOF_LOST = 10.0  # ...and when the gamblers have lost this much of their best moment (90%), the edge is gone and the bot bets small again
PROOF_HOURS = 365 * 24.0  # all trades with the current rules: a window that moves would be another way of looking again and again


def proof(rois: Sequence[float], times: Sequence[tuple[float, float]] | None = None) -> dict[str, Any]:
    """How sure a bot's record is, from the result of each trade in %: trades, what the gamblers' 1 has become, and if that is proof. ``times``: when each
    trade began and ended, infinite if it is still open. Without them they count as one after the other.

    Until 2026-12-26 they always did, and that was wrong for trades that are open together. Five coins that follow the same market were five separate wins,
    and 4% of the bots without any edge got a proof instead of 1%. Now a gambler can only bet the money that isn't in another trade (luck/engine.py)."""
    opened, closed = zip(*times, strict=True) if times else (range(len(rois)), range(len(rois)))
    done = [roi for roi, end in zip(rois, closed, strict=True) if end < math.inf]
    _, best, money = follow(rois, opened, closed)
    return {"trades": len(done), "mean": round(sum(done) / len(done), 2) if done else 0.0, "money": round(min(money, 1e6), 3), "proven": best >= PROOF_MONEY and money >= PROOF_MONEY and money >= best / PROOF_LOST}


def set_proof(bot_id: str, result: dict[str, Any], path: Path = PAPER_LEDGER) -> None:
    ledger = read_paper_ledger(path)
    entry = ledger["bots"].setdefault(bot_id, {})
    entry["proof"], entry["proven"] = result, bool(result.get("proven"))
    write_paper_ledger(ledger, path)


def set_stake(bot_id: str, tier: str, portion_sol: float | None, record: dict[str, Any], path: Path = PAPER_LEDGER) -> None:
    ledger = read_paper_ledger(path)
    entry = ledger["bots"].setdefault(bot_id, {})
    entry["tier"] = tier
    entry["record"] = record
    if portion_sol is None:
        entry.pop("portion_sol", None)
    else:
        entry["portion_sol"] = float(portion_sol)
    write_paper_ledger(ledger, path)


def set_training_flag(bot_id: str | None, training: bool, *, count: bool = False) -> None:
    ledger = read_paper_ledger()
    if bot_id is None:
        ledger["wallet"]["training"] = training
    else:
        entry = ledger["bots"].setdefault(bot_id, {})
        entry["training"] = training
        if count:
            entry["trainings"] = int(entry.get("trainings", 0)) + 1
    write_paper_ledger(ledger)
