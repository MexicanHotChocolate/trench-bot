"""Checks for the radar's screen in the app (radar/board.py). Called by tests/offline_checks.py, or alone:

    python -m tests.radar_board
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import numpy as np

Check = Callable[[str, bool], None]
CREW = [bytes([7, n]) + bytes(30) for n in range(40)]


class _Watch:
    """A radar.watch.Watch that says what it is told."""

    def __init__(self) -> None:
        self.rows: list[tuple[float, ...]] = []
        self.wallets: list[bytes] = []
        self.tokens: dict[bytes, int] = {}
        self.asked, self.last, self.highest = 0, None, 0.0

    def settle(self) -> None:
        """These trades are always in order."""


class _Market:
    """Coins, blocks and opinions by hand, with a clock that only moves when told. One block is one second here."""

    def __init__(self) -> None:
        from radar.board import Board

        self.now = 1000.0
        self.board = Board(lambda: self.now)

    def coin(self, name: str = "A", *, heard: bool = True) -> Any:
        return NS(mint=name, name=f"Coin {name}", symbol=name, created_ts=self.now, progress=5.0, born_sig="launch" if heard else "", radar=_Watch(), missed=0.0)

    def trade(self, rec: Any, at: float, chance: float | None = None, trades: int = 1, progress: float | None = None) -> None:
        self.now = at
        rec.crowd = NS(missed_pct=lambda: rec.missed)
        rec.progress = rec.progress if progress is None else progress
        for _ in range(trades):
            wallet = CREW[len(rec.radar.rows) % len(CREW)]
            rec.radar.rows.append((1.0,) * 10)
            rec.radar.wallets.append(wallet)
            rec.radar.tokens[wallet] = 1
        if chance is not None:
            rec.radar.asked, rec.radar.last = len(rec.radar.rows), chance
        self.board.look(rec, int(at))

    def shown(self, name: str) -> dict[str, Any] | None:
        return next((c for c in self.board.status()["coins"] if c["mint"] == name), None)


def check_demo(check: Check) -> None:
    """The recorded coins in python -m tools.demo."""
    from tools.demo_radar import Player

    player = Player()

    async def play() -> None:
        for _ in range(170):
            await player._step()

    asyncio.run(play())
    player._show()
    view = player.view({"learned": {}, "running": False})
    ended = [c for c in view["screen"]["coins"] if c["state"] == "crashed"]
    check("radar screen: the demo plays recorded coins through the real radar, says that it is a recording, and shows no address",
          view["demo"] and view["running"] and view["screen"]["watching"] > 5 and len(ended) >= 1 and all(c["sold"] >= 30 for c in ended) and all(c["mint"].startswith("recorded-") for c in view["screen"]["coins"]))


def check_board(check: Check) -> None:
    from radar.predict import Radar

    model = Radar.load()
    low, high = model.alarm - 0.1, model.alarm + 0.3

    m = _Market()
    rec = m.coin()
    m.trade(rec, 1001, low, trades=8, progress=10.0)
    quiet = m.shown("A")
    m.trade(rec, 1010, high, trades=5, progress=30.0)
    rang = m.shown("A")
    m.trade(rec, 1030, low, trades=5, progress=40.0)
    calm = m.shown("A")
    m.trade(rec, 1052, 0.99, trades=30, progress=3.0)  # the crash itself
    m.now = 1055.0  # heard only when somebody trades it again
    m.board.crashed(rec, CREW, 1052)
    m.trade(rec, 1056, 0.99, trades=5)
    crashed, hour = m.shown("A"), m.board.status()["hour"]
    check("radar screen: a coin goes from watching to alarm and back, and a crash says how long before it was warned, counted from the crash and not from when we heard of it",
          (quiet["state"], rang["state"], calm["state"], crashed["state"]) == ("watching", "alarm", "watching", "crashed") and calm["rang_s"] == 20 and crashed["warned_s"] == 42.0
          and crashed["sold"] == 40 and hour["crashes"] == hour["warned"] == hour["alarms"] == 1 and hour["before_s"] == 42.0 and hour["false"] == 0)
    check("radar screen: a crashed coin shows what was known before the crash, not what the crash itself made of it",
          crashed["progress"] == 40.0 and crashed["fell_to"] == 3.0 and crashed["chance"] == round(100 * low, 1) and all(p[1] < 90 for p in crashed["path"]))

    late = _Market()
    rec = late.coin()
    late.trade(rec, 1001, low, trades=8)
    late.trade(rec, 1020, high, trades=30)  # in the block of the crash
    late.board.crashed(rec, CREW, 1020)
    silent = late.board.status()
    check("radar screen: an alarm in the block of the crash is no warning, and no false alarm either", silent["hour"]["crashes"] == 1 and silent["hour"]["warned"] == silent["hour"]["alarms"] == 0
          and silent["hour"]["false"] == 0 and "warned_s" not in silent["coins"][0] and silent["hour"]["before_s"] is None)

    f = _Market()
    for n, (name, chance, trades, end) in enumerate((("rang", high, 20, f.board.gone), ("full", high, 20, f.board.graduated), ("plain", low, 20, f.board.gone), ("tiny", low, 9, f.board.gone))):
        rec = f.coin(name)
        f.trade(rec, 1001 + n, chance, trades=trades)
        end(rec)
        end(rec)  # the bot may say it twice
    after = f.board.status()
    check("radar screen: a coin that rang and did not crash is a false alarm, also when it graduated; coins with a handful of trades do not make the share look better",
          after["hour"]["false"] == 2 and after["hour"]["normal"] == 3 and after["watching"] == 0 and {c["mint"]: c["state"] for c in after["coins"]} == {"rang": "gone", "full": "graduated"})
    check("radar screen: an ended coin lets go of its trades, or an hour of them would fill the memory", all(r.watch is None for r in f.board.ended))
    f.now += 590
    still = len(f.board.status()["coins"])
    f.now += 20
    gone = len(f.board.status()["coins"])
    f.now += 3600
    check("radar screen: what ended stays for ten minutes, and after an hour nothing of it is counted", still == 2 and gone == 0 and not any(f.board.status()["hour"][k] for k in ("alarms", "false", "normal"))
          and not f.board.ended)

    h = _Market()
    holes, unheard, forgotten = h.coin("holes"), h.coin("unheard", heard=False), h.coin("forgotten")
    holes.missed = 10.0
    h.trade(holes, 1001, high, trades=20)
    h.trade(unheard, 1002, high, trades=20)
    h.trade(forgotten, 1003, low, trades=20)
    forgotten.radar = None  # the bot found out that it had missed the start
    seen = h.board.status()
    for rec in (holes, unheard):
        h.board.crashed(rec, CREW, 1010)
    blind = h.board.status()["hour"]
    check("radar screen: a coin with missed trades is not judged, one whose launch nobody heard is not shown, and their crashes are counted on their own",
          [c["mint"] for c in seen["coins"]] == ["holes"] and seen["coins"][0]["holes"] and "chance" not in seen["coins"][0] and seen["ringing"] == 0 and blind["blind"] == 2 and blind["crashes"] == 0)

    many = _Market()
    many.board.steady.share = 1.0  # or it would stop ringing after 26 coins (tests/radar_steady.py)
    for n in range(200):
        rec = many.coin(f"coin{n:03d}" + "x" * 37)
        rec.name, rec.symbol = "\u00e9<b>" * 30, "LONG" * 9
        for k in range(30 if n < 60 else 1):
            many.trade(rec, 1001 + n + k / 100, min(0.99, high + n / 1000) if n < 60 else low * n / 200, trades=8)
    full = many.board.status()
    ages = [c["age_s"] for c in full["coins"]]
    check("radar screen: at most 40 coins and a small file, whatever happens on the market, the most dangerous ones first",
          len(full["coins"]) == 40 and full["watching"] == 200 and full["ringing"] == 60 and len(json.dumps(full)) < 25_000 and full["coins"][0]["chance"] == max(c["chance"] for c in full["coins"]))
    for r in list(many.board.rows.values())[:55]:
        many.board.gone(r.rec)
    mixed = many.board.status()["coins"]
    check("radar screen: the newest coins are on it as well", "coin199" + "x" * 37 in [c["mint"] for c in mixed] and len(ages) == 40 and len({c["mint"] for c in mixed}) == len(mixed) == 40)

    _thinking(check, model)
    _through_the_bot(check)
    _in_the_app(check)


def _thinking(check: Check, model: Any) -> None:
    from radar import board as board_file
    from radar.train import SPLIT, load
    from radar.watch import Watch

    coins = [c for c in load() if c["born"] and c["start"] >= SPLIT and c["crash"] and len(c["raw"]) >= 100]
    coin = max(coins, key=lambda c: model.chance(c["raw"][:100]))
    m = _Market()
    rec = m.coin("real")
    rec.radar, rec.crowd = Watch(b"\0" * 32, 1), NS(missed_pct=lambda: 0.0)
    names = {int(w): int(w).to_bytes(32, "little") for w in np.unique(coin["wallet"])}

    def hear(a: int, b: int) -> None:
        rec.radar.rows += [tuple(float(x) for x in row) for row in coin["raw"][a:b]]
        rec.radar.wallets += [names[int(w)] for w in coin["wallet"][a:b]]
        m.board.look(rec, a + 2)

    calls: list[int] = []
    real, board_file.suspected = board_file.suspected, lambda *args: (calls.append(1), real(*args))[1]
    try:
        hear(0, 95)
        asyncio.run(m.board.think())
        row = m.board.rows["real"]
        first = (row.chance, row.asked, row.suspects, m.board.status()["coins"][0]["state"])
        hear(95, 100)
        m.now += 1
        asyncio.run(m.board.think())  # a new opinion, but the wallets were looked at a second ago
    finally:
        board_file.suspected = real
    scores = model.wallets(coin["raw"][:95], coin["wallet"][:95])
    check("radar screen: it thinks for itself with the same answers as the model, and marks the wallets above the level the model came with",
          first[:2] == (model.chance(coin["raw"][:95]), 95) and first[3] == "alarm" and first[2] == {names[w] for w, s in scores.items() if s > model.meta["suspect"]} and len(first[2]) > 0)
    check("radar screen: a coin's wallets are not scored again at once, and nothing changes for what the bots hear", len(calls) == 1 and row.asked == 100 and rec.radar.asked == 0 and rec.radar.last is None)
    m.board.crashed(rec, [names[w] for w in list(names)[:50]], 5000)
    check("radar screen: after a crash it says how many of the suspects sold in it", row.right == len(first[2] & {names[w] for w in list(names)[:50]}) and m.shown("real")["suspects"] == len(first[2]))


def _through_the_bot(check: Check) -> None:
    """Launch, buys and a mass sale through the market process: does the board hear of all of it?"""
    from solders.pubkey import Pubkey

    from chain.pump_state import TradeTick
    from math_engine.bonding_curve import CurveState
    from streams import universe as uni
    from pilot.memory import Memory
    from streams.crowd import Crews
    from streams.feed_lag import FeedLag
    from streams.operators import Operators

    def after(sol: float) -> CurveState:
        v_sol = int((30 + sol) * 1e9)
        v_tokens = 1_073_000_000 * 10**6 * 30_000_000_000 // v_sol
        return CurveState(v_tokens, v_sol, v_tokens - 279_900_000 * 10**6, v_sol - 30_000_000_000, 10**15)

    async def nothing(*_a: object) -> None:
        return None

    async def life(sales: bool) -> tuple[Any, Any, Any]:
        from radar.board import Board

        svc = object.__new__(uni.MarketService)
        svc.board, svc.cfg, svc.records, svc._followed = Board(), uni.UniverseConfig(), {}, set()
        svc.crews, svc._dump_times, svc._watching_since, svc.operators, svc.lag = Crews(), deque(), 0.0, Operators(), FeedLag()
        svc.creator_launches, svc.tracked_wallets, svc._seen_sigs, svc.slot = defaultdict(deque), set(), OrderedDict(), 1
        svc.forgotten, svc.discovered, svc._tier_wake = {}, 0, asyncio.Event()
        svc.public_logs = NS(coins=set(), hears_market=True, watch_coin=nothing, unwatch_coin=nothing)
        svc.bus, svc._event, svc.jobs = NS(ticks=NS(publish=lambda _t: None)), lambda _k, _b: None, NS(start=lambda job: job.close())
        svc.memory = Memory()
        svc.collector, svc.settings, svc._audit_queue = NS(over=lambda *_a: False), NS(has_helius=False), NS(put_nowait=lambda _m: None)
        mint, sol = Pubkey.new_unique(), 0.0
        wallets = [Pubkey.new_unique() for _ in range(45)]
        rec = svc.records[mint] = uni.TokenRecord(mint=mint, curve=mint, created_ts=time.time(), creator=wallets[0], symbol="TEST", born_sig="launch")
        await svc._follow(rec, 0)
        steps = [(w, 0.8, 100 + n) for n, w in enumerate(wallets)] + ([(w, -0.79, 300) for w in wallets] + [(Pubkey.new_unique(), 0.5, 320)] if sales else [])
        for n, (who, change, slot) in enumerate(steps):
            before, sol = after(sol), sol + change
            moved = abs(before.real_token_reserves - after(sol).real_token_reserves)
            await svc._on_trades([TradeTick(mint, who, change > 0, int(abs(change) * 1e9), moved, 0, after(sol), 0, 0, 95, 30, "", Pubkey.default(), False)], slot, f"s{n}", "")
        await svc.board.think()
        return svc, rec, svc.board.status()

    svc, rec, crashed = asyncio.run(life(True))
    coin = crashed["coins"][0]
    check("radar screen: the market process tells it about every trade and about the crash", coin["state"] == "crashed" and coin["sold"] == 45 and coin["symbol"] == "TEST" and coin["wallets"] == 46
          and 25 < coin["progress"] < 60 and coin["fell_to"] < 2 and crashed["hour"]["crashes"] == 1)
    kept = svc.memory.coins[bytes(rec.mint)]
    asyncio.run(svc._unfollow(rec))
    check("memory: the market process tells it about every launch, trade, crash and end", kept.crash and kept.buyers == 46 and kept.creator == bytes(rec.creator) and not svc.memory.coins and svc.memory.creators[bytes(rec.creator)][2] == 1.0
          and len(svc.memory.wallets) == 46 and sum(w.closed for w in svc.memory.wallets.values()) == 46)
    svc, rec, running = asyncio.run(life(False))
    asyncio.run(svc._set_tier(rec, uni.Tier.MIGRATED))
    graduated = svc.board.status()["coins"][0]["state"]
    asyncio.run(svc._unfollow(rec))
    check("radar screen: ...and about a graduation, and lets go of a coin the bot stops following", running["coins"][0]["state"] in ("watching", "alarm") and running["coins"][0]["trades"] == 45 and graduated == "graduated"
          and not svc.board.rows and rec.radar is None)


def _counted(api: Any, waiting: int) -> dict[str, Any]:
    """The app counts the new crashes in the background."""
    until = time.monotonic() + 10
    while (answer := api.radar())["learned"].get("waiting") != waiting and time.monotonic() < until:
        time.sleep(0.02)
    return answer


def _in_the_app(check: Check) -> None:
    import ui.desktop_api as app
    from radar import watch

    api, saved = app.DesktopApi(), (app.read_status, app.DesktopApi._runtime, watch.HOME)
    files: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        try:
            app.read_status, watch.HOME = files.get, Path(tmp)
            app.DesktopApi._runtime = lambda _self: None
            files["radar"] = {"ts": time.time(), "ringing": 2, "coins": [{"mint": "m" * 44, "symbol": ""}]}
            off = _counted(api, 0)
            app.DesktopApi._runtime = lambda _self: {"pid": 1, "started": time.time() - 100}
            on = api.radar()
            files["radar"]["ts"] = time.time() - 60
            old = api.radar()
            files["radar"]["ts"] = time.time() - 1000  # from before this start of the bot
            before = api.radar()
            (Path(tmp) / "history.json").write_text(json.dumps([{"ts": 5, "until": 10, "used": True}, {"ts": 9, "until": 20, "used": False}]), encoding="utf-8")
            np.savez(Path(tmp) / "coins_1.npz", crash=np.array([True, True, True, False]), start=np.array([15, 25, 30, 40]))
            learned = _counted(api, 2)["learned"]
            (Path(tmp) / "weights.npz").write_bytes(b"cut off")
            damaged = api.radar()
        finally:
            app.read_status, app.DesktopApi._runtime, watch.HOME = saved
    check("radar screen: the app tells a bot that is off, one that just started and one that has gone silent apart",
          not off["running"] and off["screen"] == {} and on["running"] and not on["old"] and on["screen"]["ringing"] == 2 and "…" in on["screen"]["coins"][0]["symbol"] and old["old"] and before["screen"] == {})
    check("radar screen: the app says what the model has learned from, how the rounds went and how many new crashes wait; a damaged file does not stop the rest",
          off["learned"]["crashes"] == 323 and off["learned"]["rounds"] == 0 and off["learned"]["waiting"] == 0 and (learned["rounds"], learned["won"], learned["waiting"], learned["needed"]) == (2, 1, 2, 40)
          and learned["last"][0]["ts"] == 9 and "error" in damaged["learned"] and damaged["running"])


def main() -> int:
    failed: list[str] = []

    def check(name: str, ok: bool) -> None:
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")
        if not ok:
            failed.append(name)

    check_board(check)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
