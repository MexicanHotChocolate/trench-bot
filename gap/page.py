"""Builds gap/index.html: why does my live bot make less than its backtest?  python -m gap.page

Everything it can do is in engine.js. Here is only the example on the page, two made-up lists where I know what went wrong, because I put it there.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
START = int(datetime(2026, 11, 1, tzinfo=UTC).timestamp())
COINS = [f"{c}/USDT" for c in ("BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "LINK", "AVAX")]
FEE = 0.001


def text(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%d %H:%M:%S.%f")


def result(a: float, b: float, short: bool = False, leverage: float = 1.0, fee: float = FEE) -> float:
    return leverage * (1 - b * (1 + fee) / (a * (1 - fee)) if short else b * (1 - fee) / (a * (1 + fee)) - 1)


def made_up(seed: int = 7, trades: int = 160, worse: float = 0.0, lost: float = 0.0, alone: float = 0.0, late: float = 0.0, fee: float = FEE, short: float = 0.0, leverage: float = 1.0, minutes: int = 5) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """A backtest and the bot that ran it live. worse: every order fills this much worse. lost and alone: how many trades only one of them makes. late: how many winners of a trailing stop turn around in real life."""
    rng, step = random.Random(seed), 60 * minutes
    back: list[dict[str, Any]] = []
    live: list[dict[str, Any]] = []
    free = dict.fromkeys(COINS, 0)

    def both(pair: str, at: int, stay: int, a: float, b: float, why: str, is_short: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        side = -1 if is_short else 1
        a2, b2 = a * (1 + side * worse), b * (1 - side * worse)
        tested = {"pair": pair, "stake_amount": 100.0, "open_date": text(at)[:19] + "+00:00", "close_date": text(at + stay)[:19] + "+00:00", "open_timestamp": at * 1000, "close_timestamp": (at + stay) * 1000, "open_rate": a, "close_rate": b, "fee_open": FEE, "fee_close": FEE,
                  "profit_ratio": result(a, b, is_short, leverage), "profit_abs": 100 * result(a, b, is_short, leverage), "exit_reason": why, "is_short": is_short, "leverage": leverage, "trade_duration": stay // 60, "is_open": False}
        real = {"id": 0, "exchange": "binance", "pair": pair, "stake_currency": "USDT", "is_open": 0, "fee_open": fee, "fee_close": fee, "open_rate": a2, "close_rate": b2, "close_profit": result(a2, b2, is_short, leverage, fee), "close_profit_abs": 100 * result(a2, b2, is_short, leverage, fee),
                "stake_amount": 100.0, "amount": 100 / a2, "open_date": text(at + rng.uniform(2, 9)), "close_date": text(at + stay + rng.uniform(2, 9)), "exit_reason": why, "strategy": "MyStrategy", "timeframe": minutes, "leverage": leverage, "is_short": int(is_short)}
        return tested, real

    at = START
    while len(back) < trades:
        at += step * rng.randint(1, 9)
        pair = rng.choice(COINS)
        if free[pair] > at:
            continue
        stay, a = step * rng.randint(1, 40), rng.uniform(1, 90)
        is_short, trailing = rng.random() < short, rng.random() < 0.4
        move = rng.uniform(0.006, 0.03) if trailing else rng.gauss(0.002, 0.012)
        why = "trailing_stop_loss" if trailing else "roi" if move > 0.01 else "stop_loss" if move < -0.015 else "exit_signal"
        tested, real = both(pair, at, stay, a, a * (1 - move if is_short else 1 + move), why, is_short)
        free[pair] = at + stay + 2 * step
        fate = rng.random()
        back.append(tested)
        if fate < lost:
            continue
        if trailing and rng.random() < late:  # in real life the price turned around inside of the candle
            _, real = both(pair, at, stay, a, a * (1 + 0.012 if is_short else 1 - 0.012), "stop_loss", is_short)
        live.append(real)
        if rng.random() < alone:
            other = rng.choice(COINS)
            if free[other] <= at:
                live.append(both(other, at + step, stay, a, a * (1 + 0.009 if is_short else 1 - 0.009), "exit_signal", is_short)[1])
                free[other] = at + stay + 3 * step
    for k, t in enumerate(live, 1):
        t["id"] = k
    end = at + 60 * step
    return {"strategy": {"MyStrategy": {"trades": back, "backtest_start_ts": (START - step) * 1000, "backtest_end_ts": end * 1000, "timeframe": f"{minutes}m", "timeframe_detail": "", "max_open_trades": len(COINS), "pairlist": COINS, "stake_currency": "USDT"}}}, live


def example() -> str:
    back, live = made_up(worse=0.0004, lost=0.06, alone=0.05, late=0.35)
    return json.dumps({"backtest": back, "live": live}, separators=(",", ":"))


def build() -> str:
    page = (HERE / "page.html").read_text(encoding="utf-8")
    exam = (HERE.parent / "luck" / "engine.js").read_text(encoding="utf-8")
    for mark, what in (("/*ENGINE*/", (HERE / "engine.js").read_text(encoding="utf-8")), ("/*EXAM*/", exam), ("/*EXAMPLE*/", example())):
        assert page.count(mark) == 1, mark
        page = page.replace(mark, what)
    return page


def main() -> None:
    page = build()
    (HERE / "index.html").write_text(page, encoding="utf-8", newline="\n")
    print(f"gap/index.html, {len(page) / 1000:.0f} KB")


if __name__ == "__main__":
    main()
