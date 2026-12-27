"""road/live.py: a bot does live exactly what it does on the recorded launches, missing trades are noticed, and nothing that's still open gets hidden. Called by tests/offline_checks.py."""

from __future__ import annotations

import contextlib
import csv
import io
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from solders.pubkey import Pubkey

from chain.pump_state import TradeTick, pump_codec
from luck.engine import read
from math_engine.bonding_curve import progress_pct
from playground import engine
from playground.__main__ import RULES, load
from radar.predict import Radar
from road import exam, learn, live

Check = Callable[[str, bool], None]
K = 32_190_000_000 * 10**15  # lamports times token units, as pump.fun counts


def _address(coin: int, wallet: int) -> Pubkey:
    return Pubkey.from_bytes(coin.to_bytes(16, "big") + wallet.to_bytes(16, "big"))


def _launch(coin: int, slot: int, **more: Any) -> tuple[int, list[tuple[str, dict[str, Any]]]]:
    return slot, [("CreateEvent", {"mint": _address(coin, 10**6), "creator": _address(coin, 0), "is_mayhem_mode": False, **more})]


def _as_heard(record: dict[str, Any], number: int) -> tuple[list[tuple[int, list]], dict[str, Any]]:
    """A recorded coin as the server would tell it, and the same coin as a recording with exactly these numbers."""
    v_sol, told, progress = 30 * 10**9, [_launch(number, record["slot"][0])], []
    for slot, wallet, sol in zip(record["slot"], record["wallet"], record["sol"], strict=True):
        before, amount = v_sol, round(abs(sol) * 1e9)
        v_sol = max(30 * 10**9, v_sol + (amount if sol > 0 else -amount))
        body = {"mint": _address(number, 10**6), "user": _address(number, wallet), "is_buy": sol > 0, "sol_amount": abs(v_sol - before), "token_amount": abs(K // before - K // v_sol), "timestamp": record["start"],
                "virtual_sol_reserves": v_sol, "virtual_token_reserves": K // v_sol, "real_sol_reserves": v_sol - 30 * 10**9, "real_token_reserves": max(1, K // v_sol - 279_900_000_000_000),
                "fee": 0, "creator_fee": 0, "fee_basis_points": 0, "creator_fee_basis_points": 0}
        told.append((slot, [("TradeEvent", body)]))
        progress.append(progress_pct(TradeTick.from_event(body).after))
    sol = [(1 if s > 0 else -1) * max(1e-9, b[0][1]["sol_amount"] / 1e9) for s, (_, b) in zip(record["sol"], told[1:], strict=True)]
    return told, {**record, "sol": sol, "progress": progress, "chance": [0.0] * len(sol), "crash": None}


def _market(rule: engine.Rule, radar: Radar | None = None) -> tuple[live.Market, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    return live.Market(rule, radar, rows.append), rows


def check_live(check: Check, launch: list[str]) -> None:
    """``launch``: the log of a real one."""
    some = [c for c in engine.recordings() if 30 <= len(c["slot"]) < 400 and max(c["progress"]) < 95][::29]
    heard, records = zip(*(_as_heard(c, k) for k, c in enumerate(some)), strict=True)
    line = sorted((event for told in heard for event in told), key=lambda e: e[0])  # all of them at once, like on a real day
    same, many = True, 0
    for rule in (load(RULES / "take_profit.py"), load(RULES / "real_crowds_only.py"), learn.as_rule(learn.EXAMPLE)):
        market, rows = _market(rule)
        for slot, events in line:
            market.hear(slot, events)
        market.tidy(everything=True)
        expected = {str(_address(k, 10**6)): round(t.result, 2) for k, r in enumerate(records) if (t := engine.play(rule, r, exam.LATE)) is not None}
        same &= {r["coin"]: r["roi_pct"] for r in rows} == expected
        many += len(expected)
    check("live: many coins at once, and every bot makes exactly the trades it makes on the recorded launches", same and many >= 20 and market.holes == 0)

    told, _ = _as_heard(max(some, key=lambda c: len(c["slot"])), 1)
    buy = lambda c: "buy" if c.trades >= 20 else None  # noqa: E731
    (gone, lost), (open_, kept) = _market(buy), _market(buy)
    for slot, events in told[:10] + told[12:]:
        gone.hear(slot, events)
    for slot, events in told[:60]:
        open_.hear(slot, events)
    early = len(kept)
    open_.tidy(everything=True)
    gone.tidy(everything=True)
    check("live: a coin with missing trades is left out", not lost and gone.holes == 1 and not gone.coins)
    check("live: what is still open when it stops is sold and counted, not hidden", early == 0 and len(kept) == 1)
    slow, late = _market(buy)
    slow.newest = told[25][0] + 60  # the server has told us newer blocks already, but this computer hasn't come to them yet
    for slot, events in told[:25]:
        slow.hear(slot, events)
    coin = next(iter(slow.coins.values()))
    check("live: when the computer falls behind, its orders get in later as well", not late and coin.player.waiting == "buy" and coin.player.due >= slow.newest)
    odd, _ = _market(buy)
    odd.hear(*_launch(5, 9, is_mayhem_mode=True))
    odd.hear(*_launch(6, 9, quote_mint=_address(1, 1)))
    odd.hear(50, pump_codec().decode_log_events(launch))
    check("live: it reads a real launch from the chain, and stays out of Mayhem coins and coins that aren't paid in SOL", odd.launches == 1 and len(odd.coins) == 1 and next(iter(odd.coins.values())).player.coin.trades == 1)

    frozen = Radar.load(live.FROZEN)
    watched, _ = _market(lambda c: said.append(c.chance), frozen)
    said: list[float] = []
    for slot, events in told[:120]:
        watched.hear(slot, events)
    raw = np.array(next(iter(watched.coins.values())).watch.rows)
    at, chance = frozen.life(raw)
    after = [float(chance[np.searchsorted(at, n, "right") - 1]) for n in range(engine.FIRST, len(raw) + 1)]
    check("live: the crash radar gets asked as often and says the same as in training", len(said) == len(after) > 80 and np.abs(np.array(said) - after).max() < 1e-3)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        out = Path(tmp) / "x.csv"
        with out.open("w", encoding="utf-8", newline="") as f:
            write = csv.DictWriter(f, live.FIELDS)
            write.writeheader()
            write.writerows({**kept[0], "bot": "x", "opened_at": f"2026-12-{d:02}T10:00:00+00:00", "closed_at": f"2026-12-{d:02}T10:00:30+00:00"} for d in range(1, 15) for _ in range(4))
        card = exam.of_trades("x", read(out.read_text(encoding="utf-8")), live=True)
        with contextlib.redirect_stdout(io.StringIO()) as words:
            missing = live.main([str(Path(tmp) / "nothing.py")])
    check("live: the exam can read its file and counts the days, and a wrong name is said in words", card.gates[5].passed is True and "14 different days" in card.gates[5].seen and missing == 1 and "There is no file" in words.getvalue())
