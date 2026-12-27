"""The AI pilot (pilot/): what it sees live is what it learned from, it never looks ahead, and it only trades when it says so. Called by tests/offline_checks.py."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
import sqlite3
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from solders.pubkey import Pubkey

import radar.watch as watch
from pilot import grow, reality, train
from pilot.look import (
    HOLD_S,
    LATE,
    NAMES,
    numbers,
    opinion_now,
    opinions,
    results,
)
from pilot.model import OWN, REALITY, Pilot, Trees
from pilot.train import Coin, first_buys, growth, load
from playground.engine import PER_PERCENT, SLOT_S, START_SOL, _buy, _result
from radar.events import tokens
from radar.predict import Radar
from radar.train import BLOCKS, SPLIT
from radar.train import load as radar_coins

Check = Callable[[str, bool], None]


def _live(coin: Coin, until: int) -> watch.Watch:
    """The coin's trades as the bot hears them, one after the other."""
    raw, seen = coin["raw"][:until], watch.Watch(b"0", 1000)
    held: dict[bytes, int] = {}
    known, slot = 0, 1000
    others: list[bytes] = []
    for buy, sol, gap, who, part, progress, _age, wallets, _sellers, app in raw:
        slot += int(gap)
        if who == 2:
            wallet = b"0"
        elif wallets > known:
            wallet = f"w{len(others)}".encode()
            others.append(wallet)
        else:  # somebody who was here before: whoever holds something, so that a sale has the right share
            wallet = next((w for w in reversed(others) if held.get(w, 0) > 0 and (buy > 0 or part > 0)), others[-1] if others else b"0")
        known = int(wallets)
        have = held.get(wallet, 0)
        amount = 1_000_000 if buy > 0 else max(0, round(part * have))
        held[wallet] = have + (amount if buy > 0 else -amount)
        seen.trade(wallet, buy > 0, float(sol), amount, slot, float(progress), int(app))
    seen.whole = True
    return seen


def check_pilot(check: Check) -> None:
    coins = [c for c in load() if len(c["at"]) >= 6]
    some = [coins[i] for i in np.linspace(0, len(coins) - 1, 25).astype(int)]
    check("pilot: it knows only the past (the numbers of a moment are the same when the rest of the coin is cut away)",
          all(np.allclose(numbers(c["raw"], c["at"]), [numbers(c["raw"][:k + 1], np.array([k]))[0] for k in c["at"]]) for c in some))
    check("pilot: it looks at most twice a second, from the 8th trade on, and never between two trades of one block",
          all((np.diff(c["raw"][c["at"], 6]) * SLOT_S >= 0.5 - 1e-9).all() and c["at"][0] >= 7 and all(k + 1 == len(c["raw"]) or c["raw"][k + 1, 6] > c["raw"][k, 6] for k in c["at"]) for c in some))
    radar = Radar.load()
    long = max(some, key=lambda c: len(c["at"]))
    ids, few = tokens(long["raw"]), long["at"][:: max(1, len(long["at"]) // 12)]
    check("pilot: the radar's opinion is the same for training and for right now", np.allclose(opinions(radar.nets, ids, few), [opinion_now(radar.nets, long["raw"][:k + 1]) for k in few], atol=1e-5))

    asked: list[tuple[Any, list[Coin]]] = []
    few_coins = [{**c, "at": c["at"][:1]} for c in load()]
    real_pool, train.ProcessPoolExecutor = train.ProcessPoolExecutor, lambda _n: contextlib.nullcontext(SimpleNamespace(map=lambda _f, jobs: (asked.extend(jobs), [[np.zeros((1, 2))] * len(g) for _, g in jobs])[1]))
    try:
        train.prepare(few_coins, radar)
    finally:
        train.ProcessPoolExecutor = real_pool
    learned = sorted((c for c in radar_coins() if c["born"] and c["start"] < SPLIT), key=lambda c: c["start"])
    marks = [c["start"] for c in learned if c["crash"]]
    edges = [marks[len(marks) * k // BLOCKS] for k in range(1, BLOCKS)]
    check("pilot: about a coin the radar learned from it only asks the one net that never saw it", sum(len(g) for _, g in asked) == len(few_coins)
          and all((len(nets) == 1 and nets[0] is radar.nets[int(np.searchsorted(edges, c["start"], "right"))]) if c["start"] < SPLIT else len(nets) == BLOCKS for nets, g in asked for c in g))
    pilot = Pilot.load()
    same = []
    old_model, old_pilot = watch.radar, watch.pilot
    watch.radar, watch.pilot = (lambda: radar), (lambda: pilot)
    try:
        for c in some[::3]:
            k = int(c["at"][len(c["at"]) // 2])
            live = _live(c, k + 1)
            heard = np.array(live.rows)
            same.append((abs(live.worth() - pilot.edge(heard, opinion_now(radar.nets, heard))), np.abs(numbers(heard, np.array([k])) - numbers(c["raw"][:k + 1], np.array([k])))[0][[0, 1, 2, 5, 9, 14, 15, 16, 17, 18, 19, 20, 41, 42]].max()))
        hole = _live(some[0], 20 if len(some[0]["raw"]) > 20 else 10)
        said = hole.worth()
        hole.whole = False
        holed = hole.worth()
        hole.whole, hole.kept = True, True
        check("pilot: live it gets the same numbers from the same trades as in training", all(a < 1e-9 and b < 1e-6 for a, b in same))
        check("pilot: it says nothing about a coin with a hole in its trades, after a crash, or with too few trades", said is not None and holed is None and hole.worth() is None and _live(some[0], 5).worth() is None)
        check("pilot: what it promised is kept with the opinion", abs(hole.promise - said - pilot.needs) < 1e-9)
    finally:
        watch.radar, watch.pilot = old_model, old_pilot

    flat = np.array([[1, 1.0, 5, 0, 0, 10.0, 5 * k, k + 1, 0, 0] for k in range(60)], float)
    fees = _result(START_SOL + PER_PERCENT * 10, _buy(START_SOL + PER_PERCENT * 10))
    jump = flat.copy()
    jump[11:, 5] = 40.0  # one block after the signal the price runs away: too late to get it, and nothing happens after that
    late = jump.copy()
    late[-1:, 5] = 0.0
    check("pilot: a purchase pays all fees, gets in late, and is over after half a minute", np.allclose(results(flat, np.array([10])), fees) and np.allclose(results(jump, np.array([10])), _result(START_SOL + PER_PERCENT * 40, _buy(START_SOL + PER_PERCENT * 40)))
          and LATE * SLOT_S > 1 and 60 * 5 * SLOT_S > HOLD_S and np.allclose(results(late, np.array([10])), results(jump, np.array([10]))))
    _trees(check)
    _files(check, pilot)
    _bot(check)
    _market(check)
    asyncio.run(_trainer(check))
    _in_the_app(check, pilot)
    _learning(check, pilot)
    page = (Path(__file__).resolve().parents[1] / "docs" / "pilot.md").read_text(encoding="utf-8")
    held, said = pilot.meta["held_out"], re.search(r"made (\d+) purchases in ([\d,]+) coins with ([+-][\d.]+)% on average .*? a random moment made ([+-][\d.]+)%", " ".join(page.split()))
    check("pilot: its page says what came out for the version that ships",
          said is not None and (int(said[1]), said[2]) == (held["trades"], f"{pilot.meta['coins']:,}") and abs(float(said[3]) - held["average"]) < 0.06 and abs(float(said[4]) - held["random"]) < 0.06 and len(pilot.meta["names"]) == len(NAMES))


def _trees(check: Check) -> None:
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(3)
    x = rng.normal(size=(3000, 6))
    x[rng.random(x.shape) < 0.1] = np.nan
    y = np.nan_to_num(x[:, 0]) * np.nan_to_num(x[:, 1]) + np.isnan(x[:, 2])
    models = [HistGradientBoostingRegressor(max_iter=20, random_state=s, early_stopping=False).fit(x, y) for s in range(2)]
    check("pilot: its own trees say the same as scikit-learn's, also where a number is missing", np.allclose(Trees.of(models)(x), np.mean([m.predict(x) for m in models], 0), atol=1e-5))


def _files(check: Check, pilot: Pilot) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        x = np.random.default_rng(0).normal(size=(50, len(NAMES)))
        mine = Pilot({**pilot.meta, "level": 1.25}, pilot.trees)
        mine.save(folder / OWN)
        (folder / REALITY).write_text(json.dumps({"pickier": 0.5}), encoding="utf-8")
        again = Pilot.newest(folder)
        fine = np.allclose(again.edges(x), pilot.trees(x) - 1.75) and again.needs == 1.75
        real = watch.HOME, watch._pilot, watch._pilot_loaded
        try:
            (folder / OWN).write_bytes(b"half a file")
            watch.HOME, watch._pilot, watch._pilot_loaded = folder, None, (-1.0, 0.0)
            survived = watch.pilot() is not None and watch.pilot().level == pilot.level
        finally:
            watch.HOME, watch._pilot, watch._pilot_loaded = real
        check("pilot: what the bot learned itself is used, reality makes it pickier, and a damaged file doesn't stop the bot", fine and survived)


def _bot(check: Check) -> None:
    from filters.anti_rug_ml import GateResult
    from math_engine.features import FeatureSnapshot
    from strategies.base import PositionView, TokenContext
    from strategies.explain import explain_entry, summarize
    from strategies.params import default_params
    from strategies.pilot import PilotBot, opinion

    bot, rules, now = PilotBot(), default_params("pilot"), 1_800_000_000.0

    def ctx(**k: Any) -> TokenContext:
        snap = FeatureSnapshot(**{f: 0 for f in FeatureSnapshot.__dataclass_fields__})
        object.__setattr__(snap, "progress", k.pop("progress", 20.0))
        said = {"born": True, "edge": k.pop("edge", 0.4), "edge_ts": now - k.pop("old", 0.2)}
        return TokenContext(**{"mint": "m", "now": now, "snap": snap, "audit": None, "gate": GateResult(False, 0.99, ("unaudited",), {}), "crowd": said, **k})

    cases = [ctx(), ctx(edge=-0.1), ctx(edge=None), ctx(old=5.0), ctx(migrated=True), ctx(is_mayhem=True), ctx(progress=0.0), ctx(progress=97.0), ctx(crowd=None), ctx(edge=0.0)]
    buys = [bot.entry(c, rules) is not None for c in cases]
    picky = {**rules, "extra_edge": 1.0}
    check("pilot bot: it buys when the AI says so just now, and only then", buys == [True] + [False] * 9 and bot.entry(ctx(), picky) is None and bot.entry(ctx(edge=1.2), picky) is not None)
    check("pilot bot: the app explains exactly what it does", all((summarize(explain_entry("pilot", c, p))[2] is None) == (bot.entry(c, p) is not None) for c in cases for p in (rules, picky)))
    fresh = opinion({"edge": 0.4, "promise": 1.1, "edge_ts": now - 1}, now)
    check("pilot bot: an opinion that is older than a second and a half doesn't count", fresh == {"edge": 0.4, "promise": 1.1} and opinion({"edge": 0.4, "edge_ts": now - 2}, now) == {} and opinion(None, now) == {})
    held = lambda ago, mark: PositionView("Bot_14", "m", "pilot", now - ago, 20.0, 100, 10, 10, 0, mark, 130, 0)  # noqa: E731
    out = [bot.exit(p, ctx(edge=None), rules) for p in (held(29, 60), held(30, 60), held(5, 4))]
    check("pilot bot: it sells after half a minute, and a normal dip doesn't scare it", out[0] is None and out[1].reason == "ride_over" and out[2].reason == "stop_loss" and bot.exit(held(3, 100), ctx(migrated=True), rules).reason == "migrated")


def _market(check: Check) -> None:
    """The market process asks it about every coin, and one that it wants is heard by the bots at once."""
    import streams.universe as uni

    mint, told, ticks = Pubkey.new_unique(), [], []
    answers = iter([None, -0.3, 0.7, -0.2])
    rec = uni.TokenRecord(mint=mint, curve=mint, created_ts=0.0, born_sig="launch", progress=12.0, pre_audited=True, following=True)
    rec.backlog = [(1, {"slot": 5}), (2, {"slot": 6})]
    rec.crowd = SimpleNamespace(read=lambda: {"born": True}, from_birth=True, missed_pct=lambda: 0.0)
    rec.radar = SimpleNamespace(worth=lambda: next(answers), chance=lambda: 0.2, highest=0.3, promise=1.9, whole=False)
    market = SimpleNamespace(cfg=uni.UniverseConfig(), _crews_known=lambda _now: True, _event=lambda _kind, body: told.append(body), _tick=lambda _rec, **t: ticks.append(t["slot"]))
    for n, now in enumerate((100.0, 100.2, 100.6, 101.2, 101.8)):  # the second one comes too soon to be asked again
        rec.crowd_changed = True
        uni.MarketService._ask_pilot(market, rec, now)
        uni.MarketService._hand_over(market, rec, {"slot": 10 + n})
        uni.MarketService._send_crowd(market, rec, now)
    check("pilot: a coin it wants goes to the bots at once, with everything that happened before, long before the others look at it",
          len(told) == 1 and told[0]["edge"] == 0.7 and told[0]["promise"] == 1.9 and told[0]["edge_ts"] == 101.2 and ticks == [5, 6, 10, 11, 12, 13, 14] and rec.wanted)

    def broken() -> float:
        raise ValueError("stumbled")

    rec.radar.worth, rec.asked = broken, 0.0
    uni.logger.disabled = True
    try:
        uni.MarketService._ask_pilot(market, rec, 200.0)
    finally:
        uni.logger.disabled = False
    check("pilot: a mistake in it doesn't stop the market process", rec.edge is None)


async def _trainer(check: Check) -> None:
    from db.schema import open_writer
    from trainer import paper_ledger
    from trainer.tournament import TrainerService

    portions: list[str] = []
    real, paper_ledger.reset_bot_portion = paper_ledger.reset_bot_portion, lambda bot_id, _why: portions.append(bot_id)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db = await open_writer(Path(tmp) / "t.sqlite3")
        try:
            svc = object.__new__(TrainerService)
            svc.db, svc._announce_genomes = db, lambda _note: None
            for n, kind in enumerate(("final_stretch", "wallet_convergence", "social_scout", "launch_ride", "wallet_convergence", "social_scout", "wallet_convergence"), 1):
                await db.execute("INSERT INTO bot_genomes (bot_id, generation, strategy_type, params_json, updated_ts) VALUES (?, 1, ?, '{}', 0)", (f"Bot_0{n}", kind))
            await svc._pilots()
            await svc._pilots()
            rows = {b: (s, json.loads(p)) for b, s, p in await (await db.execute("SELECT bot_id, strategy_type, params_json FROM bot_genomes")).fetchall()}
            notes = (await (await db.execute("SELECT COUNT(*) FROM decisions WHERE title LIKE '%became AI pilots%'")).fetchone())[0]
        finally:
            paper_ledger.reset_bot_portion = real
            await db.close()
    pilots = {b: p for b, (s, p) in rows.items() if s == "pilot"}
    check("pilot: four copiers and scouts become pilots, once, each a bit different, and the others keep their job",
          len(pilots) == 4 == len(portions) and notes == 1 and rows["Bot_01"][0] == "final_stretch" and rows["Bot_04"][0] == "launch_ride" and sorted((p["extra_edge"], p["hold_s"]) for p in pilots.values()) == [(0.0, 30), (0.0, 45), (0.5, 30), (1.5, 30)])


def _in_the_app(check: Check, pilot: Pilot) -> None:
    import ui.desktop_api as app

    api, real = app.DesktopApi(), watch.HOME
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        try:
            watch.HOME = Path(tmp)
            fresh = api.radar()["pilot"]
            (Path(tmp) / REALITY).write_text(json.dumps({"trades": 40, "average": -2.0, "pickier": 0.3}), encoding="utf-8")
            (Path(tmp) / grow.HISTORY).write_text(json.dumps([{"ts": 9, "until": 20, "used": True}]), encoding="utf-8")
            later = api.radar()["pilot"]
            until = time.monotonic() + 10
            while (answer := api.radar()["pilot"]).get("waiting") is None and time.monotonic() < until:
                time.sleep(0.02)
            (Path(tmp) / OWN).write_bytes(b"cut off")
            damaged = api.radar()
        finally:
            watch.HOME = real
    check("pilot: the app says what it has learned from, how many new coins wait and how its paper trades end; a damaged file doesn't stop the rest",
          fresh["coins"] == pilot.meta["coins"] and fresh["reality"] is None and later["reality"]["trades"] == 40 and later["last"]["used"] and answer["waiting"] == 0 and "error" in damaged["pilot"] and "coins" in damaged["learned"])


def _learning(check: Check, pilot: Pilot) -> None:
    promises = [(1.0, -10.0)] * 200
    gap = 1.0 - float(growth(np.array([-10.0]))[0])
    first = reality.check(promises)
    check("pilot: if its paper trades end worse than promised it gets pickier, slowly, never bolder, and few trades change nothing",
          abs(first["pickier"] - gap * 200 / 300) < 0.002 and reality.check([(0.1, 20.0)] * 500)["pickier"] == 0.0 and reality.check(promises[:10])["pickier"] == 0.0 and reality.check([])["trades"] == 0 and reality.check([(9.0, -90.0)] * 900)["pickier"] == reality.MOST)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder, database = Path(tmp), Path(tmp) / "bot.sqlite3"
        db = sqlite3.connect(database)
        db.execute("CREATE TABLE positions_ledger (strategy_type TEXT, closed_ts_ms INTEGER, status TEXT, net_realized_roi_pct REAL, entry_holders_json TEXT)")
        made = int(1000 * pilot.meta.get("made", 0)) + 5000
        db.executemany("INSERT INTO positions_ledger VALUES (?, ?, ?, ?, ?)", [("pilot", made, "CLOSED_TIME", -10.0, json.dumps({"promise": 1.0, "edge": 0.2}))] * 200 + [("pilot", made, "REVERTED_ENTRY", -99.0, json.dumps({"promise": 1.0}))] * 50
                       + [("final_stretch", made, "CLOSED_SL", -50.0, json.dumps({"promise": 1.0}))] * 50 + [("pilot", None, "OPEN", 0.0, json.dumps({"promise": 1.0}))])
        db.commit()
        db.close()
        rounds = [reality.update(database, folder)["pickier"] for _ in range(4)]
        check("pilot: the reality check reads only its own finished trades, and repeating it doesn't make it pickier and pickier", len(set(rounds)) == 1 and abs(rounds[0] - first["pickier"]) < 0.002 and Pilot.newest(folder).pickier == rounds[0])

    rng = np.random.default_rng(5)

    def world(n: int) -> list[Coin]:
        """Coins where the first number says what a purchase makes."""
        out = []
        for i in range(n):
            x = np.full((4, len(NAMES)), 0.0)
            x[:, 0] = rng.normal(size=4)
            out.append({"x": x, "y": 25 * x[:, 0] - 10 + rng.normal(0, 5, 4), "at": np.arange(4), "start": int(time.time()) - 10**6 + i, "crash": False, "trades": 20})
        return out

    def knows(sign: float) -> Pilot:
        """A single tree with one question."""
        tables = {"feature": np.array([0, -1, -1]), "limit": np.array([1.0, 0, 0]), "missing_left": np.array([True, False, False]), "left": np.array([1, 0, 0]), "right": np.array([2, 0, 0]), "value": np.array([0, -sign, sign]), "root": np.array([0])}
        return Pilot({"level": 0.0, "coins": 1, "since": 0, "until": 0, "made": 1}, Trees(tables, 0.0))

    fresh = world(1200)
    clever, clueless = knows(1.0), knows(-1.0)
    better, worse, equal = grow.duel(clueless, clever, fresh), grow.duel(clever, clueless, fresh), grow.duel(clever, clever, fresh)
    check("pilot: in the duel the better one wins, the worse one and an equal one don't", better["sure"] == 1.0 and better["growth"][1] > better["growth"][0] and worse["sure"] == 0.0 and equal["sure"] == 0.0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        real = {n: getattr(grow, n) for n in ("prepare", "fit", "collected", "new_coins")}
        rounds = []
        try:
            grow.prepare, grow.collected, grow.new_coins = (lambda c, *_a: c), (lambda _f: fresh), (lambda _f: 9999)
            clueless.save(folder / OWN)
            for next_one in (clever, clueless):
                grow.fit = lambda c, _say, p=next_one: (rounds.append(max(x["start"] for x in c)), p)[1]
                grow.grow(folder, [], say=lambda _t: None)
            kept, told = Pilot.newest(folder), grow.history(folder)
            grow.new_coins = lambda _f: 10
            few = grow.grow(folder, [], say=lambda _t: None)
        finally:
            for n, f in real.items():
                setattr(grow, n, f)
        judged_from = fresh[int(1200 * (1 - grow.TEST_SHARE))]["start"]
        check("pilot: a better one takes over, a worse one doesn't, it's never judged on coins it learned from, and too few new coins are no reason to learn",
              [r["used"] for r in told] == [True, False] and kept.edges(np.full((1, len(NAMES)), 2.0))[0] > 0 and all(r < judged_from for r in rounds) and few is None and "stays" in grow.tell(told[1]))
    buys = first_buys(fresh[:50], [c["x"][:, 0] for c in fresh[:50]], 1.0)
    want = [next((float(y) for x, y in zip(c["x"][:, 0], c["y"], strict=True) if x >= 1.0), math.nan) for c in fresh[:50]]
    check("pilot: one purchase per coin, the first moment that is worth it", np.allclose(buys, want, equal_nan=True))
