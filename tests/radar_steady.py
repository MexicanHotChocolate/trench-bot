"""The alarm that keeps its promise while the market changes (radar/guarantee.py, Steady). Called by tests/offline_checks.py."""

from __future__ import annotations

import json
import random
import tempfile
from collections.abc import Callable
from pathlib import Path


def _enemy(kind: str, seed: int, coins: int = 2500) -> float:
    """Normal coins whose highest chance an enemy picks after seeing the level. Returns how far the false alarms ever got above what the proof allows."""
    from radar.guarantee import PROMISE, Steady

    r, alarm, alive, most, over, false, worst = random.Random(seed), Steady(0.3), [], 0, 0, 0, float("-inf")
    together = r.choice([1, 2, 5, 20, 60])
    while over < coins:
        if len(alive) < together and (kind == "all at once" or r.random() < 0.6):
            for _ in range(together - len(alive) if kind == "all at once" else 1):
                level = alarm.level
                ring = {"always": True, "all at once": True, "waits": alarm.share > r.choice([0.05, 0.1]), "by chance": r.random() < r.choice([0.05, 0.5]), "quiet first": over % 1200 > 900}[kind]
                top = min(1.0, level + 1e-6) if ring else 0.0
                alive.append((top, top > level))
            most = max(most, len(alive))
        elif alive:
            top, rang = alive.pop(r.randrange(len(alive)))
            alarm.ended(top, rang)
            over, false = over + 1, false + rang
            worst = max(worst, false - (PROMISE * over + PROMISE / alarm.STEP + (1 - PROMISE) * most))
    return worst


def check_steady(check: Callable[[str, bool], None]) -> None:
    from radar.guarantee import PROMISE, Steady
    from radar.predict import Radar
    from tests.radar_board import CREW, _Market

    worst = max(_enemy(kind, seed) for kind in ("always", "all at once", "waits", "by chance", "quiet first") for seed in range(6))
    check("steady alarm: even a market that sees the level and does its worst never gets more false alarms than the proof allows, and it can get that many", -1.0 < worst < 1e-6)

    model = Radar.load()
    m = _Market()
    m.board.steady.recent.extend([0.02] * 140 + [0.5] * 10)
    first = m.coin("first")
    m.trade(first, 1001, 0.4, trades=20)
    born_with, before = m.board.rows["first"].alarm, m.board.steady.share
    for n in range(5):  # false alarms, so the level goes up
        rec = m.coin(f"f{n}")
        m.trade(rec, 1002 + n, 0.9 + n / 100, trades=20)
        m.board.gone(rec)
    m.trade(first, 1030, 0.45, trades=5)
    after, second = m.board.steady.share, m.coin("second")
    m.trade(second, 1031, 0.4, trades=20)
    check("steady alarm: false alarms make it stricter for the coins born after them, while a coin that is alive keeps its level",
          born_with == 0.5 and m.board.rows["first"].alarm == 0.5 and m.board.rows["second"].alarm >= 0.9 and abs(before - after - 5 * Steady.STEP * (1 - PROMISE)) < 1e-9
          and m.shown("first")["alarm"] == 50.0 and m.board.status()["alarm"] >= 90)
    m.board.steady.share, none_left = -0.001, m.coin("none left")
    m.trade(none_left, 1035, 1.0, trades=20)
    check("steady alarm: with no share left nothing rings, however sure the radar is", m.shown("none left")["state"] == "watching" and m.board.status()["alarm"] == 100.0)
    share = m.board.steady.share
    m.board.crashed(second, CREW, 5000)
    few = m.coin("few")
    m.trade(few, 1040, 0.1, trades=9)
    m.board.gone(few)
    check("steady alarm: a crash or a coin with a handful of trades does not move it", m.board.steady.share == share)

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "radar" / "alarm.json"
        one = Steady.carry_on(model, path)
        fresh = one.level
        for n in range(100):
            one.ended(n / 100, n > 90)
        two = Steady.carry_on(model, path)
        newer = Radar({**model.meta, "alarm": 0.7, "recent": [0.6] * 150}, model.nets)
        three = Steady.carry_on(newer, path)
        path.write_text('{"share": "x", "recent": 7', encoding="utf-8")
        four = Steady.carry_on(model, path)
        path.write_text(json.dumps({"share": float("nan"), "model": one.model, "recent": [2, None]}), encoding="utf-8")
        five = Steady.carry_on(model, path)
    check("steady alarm: it goes on after a restart, a new model keeps the share but not the old coins, and a damaged file means a fresh start",
          fresh == model.alarm and abs(two.share - one.share) < 1e-5 and two.level == one.level and three.share == two.share and three.level == 0.6
          and all(s.share == PROMISE and s.level == model.alarm for s in (four, five)))
