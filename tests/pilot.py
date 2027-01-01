"""The AI pilot (pilot/): what it sees live is what it learned from, it never looks ahead, and it only trades when it says so. Called by tests/offline_checks.py."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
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
from pilot import drift, grow, reality, stress, train
from pilot.look import (
    HOLD_S,
    LATE,
    NAMES,
    SEEN,
    SENSES,
    numbers,
    opinion_now,
    opinions,
    results,
)
from pilot.memory import NAMES as MEMORY
from pilot.memory import Memory
from pilot.model import OWN, REALITY, Pilot, Trees, twice
from pilot.train import COINS, Coin, first_buys, growth, load
from playground.engine import PER_PERCENT, SLOT_S, START_SOL, _buy, _result
from radar.events import tokens
from radar.grow import watched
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
    few_coins = [{**c, "at": c["at"][:1], "memory": c["memory"][:1]} for c in load()]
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
            first, now = live.worth(), pilot.edge(heard, opinion_now(radar.nets, heard))
            same.append((abs(live.before - now) + (first is not None), np.abs(numbers(heard, np.array([k])) - numbers(c["raw"][:k + 1], np.array([k])))[0][[0, 1, 2, 5, 9, 14, 15, 16, 17, 18, 19, 20, 41, 42]].max()))
        hole = _live(some[0], 20 if len(some[0]["raw"]) > 20 else 10)
        hole.worth()
        hole.before = 5.0
        said, now, promise = hole.worth(), hole.before, hole.promise
        third = (hole.before, hole.worth())[1]
        hole.before = -3.0
        doubted = hole.worth()
        check("pilot: it has to want a coin twice in a row, live like in training", said == min(5.0, now) == now == third and doubted == min(-3.0, now) and np.array_equal(twice(np.array([4.0, 2.0, 3.0, -1.0, 5.0])), [-np.inf, 2.0, 2.0, -1.0, -1.0]))
        hole.whole = False
        holed = hole.worth()
        hole.whole, hole.kept = True, True
        check("pilot: live it gets the same numbers from the same trades as in training", all(a < 1e-9 and b < 1e-6 for a, b in same))
        check("pilot: it says nothing about a coin with a hole in its trades, after a crash, or with too few trades", said is not None and holed is None and hole.worth() is None and _live(some[0], 5).worth() is None)
        check("pilot: what it promised is kept with the opinion", abs(promise - said - pilot.needs) < 1e-9)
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
    _steps(check)
    _drift(check)
    _files(check, pilot)
    _bot(check)
    _market(check)
    asyncio.run(_trainer(check))
    _stored(check, radar)
    _remembers(check)
    _holders(check)
    _senses(check)
    _walks(check)
    _whole_round(check)
    _harder(check, coins)
    _account(check)
    _in_the_app(check, pilot)
    _learning(check, pilot)
    _page(check, pilot)


def _trees(check: Check) -> None:
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(3)
    x = rng.normal(size=(3000, 6))
    x[rng.random(x.shape) < 0.1] = np.nan
    y = np.nan_to_num(x[:, 0]) * np.nan_to_num(x[:, 1]) + np.isnan(x[:, 2])
    models = [HistGradientBoostingRegressor(max_iter=20, random_state=s, early_stopping=False).fit(x, y) for s in range(2)]
    check("pilot: its own trees say the same as scikit-learn's, also where a number is missing", np.allclose(Trees.of(models)(x), np.mean([m.predict(x) for m in models], 0), atol=1e-5))


def _drift(check: Check) -> None:
    """A market with two moods. What works in one of them fails in the other (pilot/drift.py)."""
    rng, mood = np.random.default_rng(0), np.r_[np.zeros(6), np.ones(8), np.zeros(10)]
    part, now = np.repeat(np.arange(24), 200), 20
    x = rng.normal(size=(len(part), 3))
    y = np.where(mood[part] == 0, 2, -2) * x[:, 0] + rng.normal(size=len(x))
    weights = []
    for answers in (y, np.where(part >= now, 99 * rng.normal(size=len(y)), y)):
        lines = drift.Lines(x, answers, part)
        likes = {t: drift.likeness(lines, t) for t in range(3, now + 1)}
        weights.append(drift.weigh(likes[now], drift.learn_how(lines, likes, now)))
    check("pilot: it finds out which old parts of the market are like today, without looking at what comes next", weights[0][mood[:now] == 0].min() > 3 * weights[0][mood[:now] == 1].max() and np.array_equal(*weights))
    r, page = json.loads(drift.OUT.read_text(encoding="utf-8")), (Path(__file__).resolve().parents[1] / "docs" / "what-failed.md").read_text(encoding="utf-8")
    october, december = r["October"]["learned"], r["December"]["learned"]
    told = f"(it knew {october['with']:.1f}% of what happens instead of {october['without']:.1f}%)", f"{december['with']:.1f}% instead of {december['without']:.1f}%", f"only got to {r['December']['newer counts more']['with']:.1f}%"
    check("pilot: the page says honestly that forgetting old coins didn't help", not drift.verdict(r) and all(t in page for t in told))


def _steps(check: Check) -> None:
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(6)
    x = np.stack([rng.normal(size=4000), rng.exponential(size=4000), rng.integers(0, 3, 4000).astype(float)], 1)
    x[rng.random(x.shape) < 0.1] = np.nan
    steps = train.Steps(x)
    rounded = steps(x)
    model = HistGradientBoostingRegressor(max_iter=30, early_stopping=False, random_state=0).fit(rounded, np.nan_to_num(x[:, 0]) - np.nan_to_num(x[:, 1]))
    fresh = np.vstack([x, rng.normal(size=(2000, 3)) * 3])
    check("pilot: rounding the numbers makes the training 15 times faster and changes no answer", np.allclose(Trees.of([model]).snapped(steps.edges)(fresh), model.predict(steps(fresh)), atol=1e-5)
          and np.array_equal(np.isnan(rounded), np.isnan(x)) and all(len(e) < 255 for e in steps.edges))


def _files(check: Check, pilot: Pilot) -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        x = np.random.default_rng(0).normal(size=(50, len(NAMES)))
        mine = Pilot({**pilot.meta, "level": 1.25}, pilot.trees)
        mine.save(folder / OWN)
        (folder / REALITY).write_text(json.dumps({"pickier": 0.5}), encoding="utf-8")
        again = Pilot.newest(folder)
        fine = np.allclose(again.edges(x), pilot.edges(x) + pilot.needs - 1.75) and again.needs == 1.75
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
    rec.radar = SimpleNamespace(worth=lambda _remembered: next(answers), chance=lambda: 0.2, highest=0.3, promise=1.9, whole=False)
    market = SimpleNamespace(memory=Memory(), cfg=uni.UniverseConfig(), _crews_known=lambda _now: True, _event=lambda _kind, body: told.append(body), _tick=lambda _rec, **t: ticks.append(t["slot"]))
    for n, now in enumerate((100.0, 100.2, 100.6, 101.2, 101.8)):  # the second one comes too soon to be asked again
        rec.crowd_changed = True
        uni.MarketService._ask_pilot(market, rec, now)
        uni.MarketService._hand_over(market, rec, {"slot": 10 + n})
        uni.MarketService._send_crowd(market, rec, now)
    check("pilot: a coin it wants goes to the bots at once, with everything that happened before, long before the others look at it",
          len(told) == 1 and told[0]["edge"] == 0.7 and told[0]["promise"] == 1.9 and told[0]["edge_ts"] == 101.2 and ticks == [5, 6, 10, 11, 12, 13, 14] and rec.wanted)

    def broken(_remembered: Any) -> float:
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
          len(pilots) == 4 == len(portions) and notes == 1 and rows["Bot_01"][0] == "final_stretch" and rows["Bot_04"][0] == "launch_ride" and len({(p["extra_edge"], p["hold_s"]) for p in pilots.values()}) == 4 and max(p["extra_edge"] for p in pilots.values()) == max(1.0, Pilot.load().meta["pickier"]["3%"]["extra"]))


def _stored(check: Check, radar: Radar) -> None:
    """What the radar answered while a coin was alive is stored with it, and learned from without asking again."""
    from radar.collect import Collector, read

    coin = next(c for c in load() if not c["crash"] and 60 < len(c["raw"]) < 200)
    live, asked = _live(coin, 1), []
    whole = _live(coin, len(coin["raw"]))
    old, watch.radar, watch.pilot = (watch.radar, watch.pilot), (lambda: radar), Pilot.load
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        try:
            for k, trade in enumerate(whole.heard[1:], 2):
                live.trade(*trade)
                live.whole = True
                if k >= 8 and k % 5 == 0:
                    live.worth(np.arange(len(MEMORY)) + k)
                    asked.append(k)
            quiet = _live(coin, len(coin["raw"]))  # one that was never asked about, like in files from before the pilot
            box = Collector(Path(tmp))
            box.known = frozenset
            done = box.over(live), box.over(quiet)
            box.write(box.take())
            d = read(sorted(Path(tmp).glob("*.npz")))
            two = train.unpack(d)
            nets = SimpleNamespace(meta={"until": 0}, own=True, nets=radar.nets)
            told = [c for c in two if "said" in c]
            real_pool, train.ProcessPoolExecutor = train.ProcessPoolExecutor, None  # asking again would stumble here
            try:
                x = train.prepare([dict(told[0])], nets)[0]["x"]
            finally:
                train.ProcessPoolExecutor = real_pool
            late = _live(coin, 30)
            late.worth()
            before = len(late.answers)
            late.trade(b"slow", True, 1.0, 5, late.slots[10], 12.0)
            late.settle()
        finally:
            watch.radar, watch.pilot = old
    right = np.array([opinion_now(radar.nets, coin["raw"][:k]) for k in asked[:4]])
    check("pilot: the radar's live answers are stored with the coin and learned from, nobody is asked twice", done == (True, True) and len(two) == 2 and len(told) == 1 and (told[0]["at"] + 1).tolist() == asked and x.shape == (len(asked), len(NAMES))
          and np.allclose(x[:4, SEEN:SEEN + 2], [a[1:3] for a in live.answers[:4]], atol=1e-4) and np.isfinite(right).all() and np.allclose(x[:, SEEN + 2:], [np.arange(len(MEMORY)) + k for k in asked]))
    check("pilot: if a trade arrives late, answers about the wrong order are thrown away", before == 1 and late.answers == [])


def _remembers(check: Check) -> None:
    def told(m: Memory, coin: str, now: float) -> dict[str, float]:
        return dict(zip(MEMORY, m.about(coin, now).tolist(), strict=True))

    m, now = Memory(), 1000.0
    for n in range(6):  # one who always wins and one who always loses, in six coins of the same creator
        m.launched(f"c{n}", "maker", now)
        m.traded(f"c{n}", "winner", True, 1.0, 100, 1.0, 5.0, now + 1)
        m.traded(f"c{n}", "loser", True, 1.0, 100, 1.5, 10.0, now + 2)
        m.traded(f"c{n}", "winner", False, 1.5, 100, 1.5, 12.0, now + 40)
        m.traded(f"c{n}", "loser", False, 0.5, 100, 0.5, 4.0, now + 41)
        if n == 5:
            m.crashed("c5")
        m.over(f"c{n}")
        now += 60
    m.launched("new", "maker", now)
    empty = told(m, "new", now)
    m.traded("new", "winner", True, 1.0, 100, 1.0, 5.0, now + 1)
    first = told(m, "new", now + 1)
    m.traded("new", "loser", True, 1.0, 100, 1.0, 5.0, now + 2)
    m.traded("new", "stranger", True, 1.0, 100, 1.0, 5.0, now + 3)
    then = told(m, "new", now + 3)
    m.traded("new", "winner", False, 9.0, 100, 9.0, 50.0, now + 4)
    after = told(m, "new", now + 4)
    check("memory: it knows who did well in the coins before, who came over together and what the creator launched", first["their results"] > 0 and first["good traders among them"] == 1 and then["buyers seen before"] == 2 / 3 and then["came from the same coin"] == 2 / 3
          and then["their results"] < first["their results"] and empty["creator's coins before"] == 6 and empty["how far those got"] == 12.0 and empty["creator's last crashed"] == 1.0 and empty["buyers seen before"] == 0.0)
    check("memory: what somebody makes in this very coin says nothing about it, only that a good trader has left", after["their results"] == then["their results"] and after["good traders who sold again"] == 1 and then["good traders who sold again"] == 0)
    check("memory: it says nothing about a coin it doesn't know, and holding a dead coin is a loss", all(np.isnan(list(told(m, "?", now).values()))) and (m.traded("new", "holder", True, 1.0, 5, 1.0, 5.0, now + 5), m.over("new"), m.wallets["holder"].result < -2)[2])
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        keys = [bytes([1]) * 31 + b"\0", b"\0" * 32, bytes(range(32))]
        real, file = Memory(), Path(tmp) / "memory.npz"
        real.launched("a", keys[2], 5.0)
        for i, k in enumerate(keys):
            real.traded("a", k, True, 1.0, 10, 1.0, 1.0, 5.0 + i)
            real.traded("a", k, False, 1.0 + i, 10, 1.0, 1.0, 9.0 + i)
        real.over("a")
        real.save(file)
        back = Memory.load(file)
        file.write_bytes(b"cut off")
        try:
            Memory.load(file)
            loud = False
        except Exception:
            loud = True
        check("memory: it survives a restart, also wallets that end in zeros", set(back.wallets) == set(keys) and all((back.wallets[k].coins, back.wallets[k].won, back.wallets[k].result) == (real.wallets[k].coins, real.wallets[k].won, real.wallets[k].result) for k in keys)
              and back.creators == {keys[2]: real.creators[keys[2]]} and loud and Memory.load(Path(tmp) / "none.npz").wallets == {})
    crowd = Memory()
    for i in range(300):
        crowd.launched(i, "x", float(i))
        crowd.traded(i, f"w{i}", True, 1.0, 1, 1.0, 1.0, float(i))
    from pilot import memory as mem

    most, mem.MOST_WALLETS = mem.MOST_WALLETS, 100
    try:
        crowd.tidy()
    finally:
        mem.MOST_WALLETS = most
    check("memory: it doesn't grow forever, the ones heard of last stay", len(crowd.wallets) <= 100 and "w299" in crowd.wallets and "w0" not in crowd.wallets)


def _whole_round(check: Check) -> None:
    """One real round of learning with real coins, only with tiny trees. Nothing is replaced by a dummy here: once every round crashed and all the other
    checks were fine, because they only had coins the radar had already looked at."""
    with np.load(COINS) as z:
        everything = {k: z[k] for k in z.files}
    ends, born = np.cumsum(everything["trades"]), np.flatnonzero(everything["from_birth"] & (everything["trades"] >= train.LEAST_TRADES) & (everything["trades"] < 60))
    newer = born[everything["start"][born] >= SPLIT][:60]
    part = {k: np.concatenate([v[ends[i] - everything["trades"][i]:ends[i]] for i in newer]) if len(v) == ends[-1] else v[newer] for k, v in everything.items()}
    base = [c for c in load() if c["start"] < SPLIT and len(c["raw"]) < 60][:40]
    real = {n: getattr(train, n) for n in ("SETTINGS", "CAREFUL", "SENSES")}, grow.MIN_NEW, grow.FAIR
    tiny = {"max_iter": 3, "max_leaf_nodes": 4, "min_samples_leaf": 20}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        np.savez(folder / "coins_1.npz", **part)
        try:
            train.SETTINGS, train.CAREFUL, grow.MIN_NEW = tiny, tiny, 50
            said: list[str] = []
            unfair = grow.grow(folder, list(base), say=said.append)  # the version that ships has learned all of these coins
            grow.FAIR, old = 20, Pilot.load()
            old.meta["until"] = SPLIT
            old.save(folder / OWN)
            train.SENSES = {k: SENSES[k] for k in ("the coin", "the coin and the radar")}
            waiting, done = grow.new_coins(folder), grow.grow(folder, base, say=lambda _t: None)
        finally:
            for n, v in real[0].items():
                setattr(train, n, v)
            grow.MIN_NEW, grow.FAIR = real[1:]
        told = grow.history(folder)
        check("pilot: a whole round of learning works with real coins, from the files of the bot to the duel", waiting == 60 and done is not None and done["coins"] == 75 and done["tested_on"] == 25 and told == [done] and all(np.isfinite(c["x"][:, SEEN]).all() for c in base)
              and all("raw" not in c for c in base))

        check("pilot: the old one never gets tested on coins it has learned", unfair is None and said == ["Only 0 coins are new for both, it takes 100."])

        def bad() -> None:
            raise KeyError("raw")

        try:
            watched(folder, grow.TROUBLE, bad)
        except KeyError:
            why = grow.stumbled(folder)
        fine = watched(folder, grow.TROUBLE, lambda: None), grow.stumbled(folder), grow.stumbled(folder / "nowhere")
        check("pilot: if learning crashes, the bot can say why, until it works again", why.startswith("KeyError: 'raw' (20") and fine == (0, "", ""))


def _harder(check: Check, coins: list[Coin]) -> None:
    """pilot/stress.py: the same purchases under worse conditions."""
    some = [(c["raw"], int(k)) for c in coins[::60] for k in c["at"][::9]]
    test = [float(results(raw, np.array([k]))[0]) for raw, k in some]
    check("stress: without anything harder it's exactly the result of the test", np.allclose([stress.again(raw, k) for raw, k in some], test))
    check("stress: worse prices cost money every time", all(stress.again(raw, k, worse=2) < t for (raw, k), t in zip(some, test, strict=True)))
    raw = np.zeros((4, 10))
    raw[:, 5], raw[:, 6] = (10, 10, 40, 100), (0, 3, 20, 100)  # the price jumps at block 20, and at block 100 the curve is full
    check("stress: a late order pays the later price, and a buy can fail because of that", stress.again(raw, 0) > 3 * stress.again(raw, 0, late=20) > 0 and stress.again(raw, 0, most=15) is not None and stress.again(raw, 0, late=20, most=15) is None
          and stress.again(raw, 0, full=0) < -99)
    check("stress: the usual network fee instead of the one the tests assume, calculated in two ways", np.allclose(stress.cheaper(test), [stress.again(raw, k, network=stress.USUAL) for raw, k in some]) and all(c > t for c, t in zip(stress.cheaper(test), test, strict=True)))
    one_payer, alone = [90.0] * 6 + [-9.0] * 40, list(range(46))
    together = [0] * 6 + list(range(1, 41))
    check("stress: if one person paid for everything, that's far less certain than six lucky coins", stress.ends_up([1.0, 2.0]) == 1.0 and stress.ends_up(one_payer) == stress.ends_up(one_payer, alone) and stress.ends_up(one_payer, together) < stress.ends_up(one_payer) - 0.1
          and stress.best_payer(one_payer, [float(g) for g in together])[1].sum() == 6 and [train.family(b) for b in (19.979, 19.98, 5)] == [19.98, 19.98, 5.0])


def _page(check: Check, pilot: Pilot) -> None:
    from pilot.account import PURCHASES, many, play

    home, flat = Path(__file__).resolve().parents[1], lambda t: " ".join(t.split())
    page, readme = (flat((home / p).read_text(encoding="utf-8")) for p in ("docs/pilot.md", "README.md"))
    new, walked = pilot.meta["newer"], pilot.meta["walk"]
    strict = f"{new['trades']} purchases, {new['average']:+.1f}% on average (range {new['low']:+.0f}% to {new['high']:+.0f}%), and {new['without_best']:+.1f}% without the best one"
    rows = [f"| {r['promise']} | {r['trades']} | {r['average']:+.1f}% (±{r['range']:.0f}) | {r['without_best_3']:+.1f}% |" for r in walked]
    check("pilot: its page says what came out for the version that ships", strict in page and all(r in page for r in rows) and pilot.meta["senses"].removesuffix(", carefully") in page)
    october = json.loads((home / "pilot" / "october.json").read_text(encoding="utf-8"))
    ships, during, strangers, back = (october[k] for k in ("the version that ships", "always learned from the past, normal", "always learned from the past, strangers only, normal", "learned from that day, trades my recordings, normal"))
    check("pilot: the README says what it made in my recordings, and what it lost on a day it had never seen", f"{walked[0]['average']:+.1f}% ({walked[0]['trades']} purchases" in readme and f"**{ships['average']:+.1f}%** ({ships['trades']} purchases, range {ships['low']:.0f}% to {ships['high']:.0f}%)" in readme
          and f"{during['average']:+.1f}% ({during['trades']} purchases" in readme and f"{october['coins']:,} coins" in readme)
    check("pilot: so does its page", all(f"| {r['trades']} | {r['average']:+.1f}% | {r['low']:+.1f} to {r['high']:+.1f} | {r['row_up']:.0%} |" in page for r in (ships, during, strangers, back)) and f"{october['moments']:,} more moments" in page
          and f"A random moment lost {-october['random']['that day']:.1f}%" in page and abs(np.mean(ships["results"]) - ships["average"]) < 0.06 and len(ships["results"]) == ships["trades"])
    bought = json.loads(PURCHASES.read_text(encoding="utf-8"))
    live = next(v["results"] for k, v in bought.items() if k.startswith("Always"))
    twenty = many(np.array(live), 0.33, 0.1)
    where = next(v["bought"] for k, v in bought.items() if k.startswith("Always"))
    raws = {c["row"]: c["raw"] for c in load()}
    told, ok = {}, []
    for least in ("0", "1"):
        r = {n: np.array(stress.replay(where[least], raws, c)) for n, c in stress.HARDER.items()}
        told[least] = [f"{r[n].mean():+.1f}% | {stress.ends_up(r[n], draws=stress.DRAWS):.0%}" for n in (list(r)[k] for k in (0, 2, 5, 7))]
        test = next(iter(r.values()))
        people = [train.family(raws[c][0, 1]) for c, _ in where[least]]
        _, own = stress.best_payer(test, people)
        ok += [f"{stress.ends_up(test, people):.0%} if it promised at least 1" in page] if least == "1" else [
            np.allclose(test, live, atol=0.006), f"The AI bought {own.sum()} of these coins and made {test[own].mean():+.1f}%" in page,
            f"the other {(~own).sum()} purchases made {test[~own].mean():+.1f}%, and 50 in a row end in profit in only {stress.ends_up(test[~own]):.0%}" in page, f"Without their coins it's {test[~own].mean():+.1f}%" in readme, f"not only which coin, it's {stress.ends_up(test, people):.0%}" in page]
    check("stress: the page says what the command says, also the part about the one person", all(ok) and all(f"| {a} | {b} |" in page for a, b in zip(told["0"], told["1"], strict=True)))
    there, drawn = play(np.array(ships["results"]), 0.33, 0.1), many(np.array(ships["results"]), 0.33, 0.1)
    kinder = [float(stress.cheaper([r["average"]])[0]) for r in (ships, during)]
    check("stress: the page says what the real network fees change", f"would have lost {-kinder[0]:.1f}% instead of {-ships['average']:.1f}%, and the one that learns during the day {-kinder[1]:.1f}% instead of {-during['average']:.1f}%" in page)
    check("account: the page says what $20 would have become on that day", f"In October 0.33 SOL became {there['end']:.3f}" in page and f"only 1 in {round(1 / drawn['up'], -2):.0f} ended higher" in page)
    check("account: and in my recordings", len(live) == walked[0]["trades"] and f"usually {twenty['typical']:.2f} SOL" in page and f"1 in 10 below {twenty['bad']:.2f}" in page and f"cut in half on the way in {twenty['halved']:.0%}" in page)


def _walks(check: Check) -> None:
    """The test that is like real life must never let it see the future."""
    rng = np.random.default_rng(1)
    coins = [{"x": rng.normal(size=(20, 3)).astype(np.float32), "target": rng.normal(size=20), "at": np.arange(20), "start": i, "family": 9.0 if i % 10 == 0 else 1.0} for i in range(60)]
    seen, people, real = [], [], train._learn
    train._learn = lambda past, _c, settings: (seen.append((max(c["start"] for c in past), len(past))), lambda x: np.zeros(len(x)))[1]
    try:
        traded, said = train.walk(coins, [0, 1, 2], train.SETTINGS, start=20, step=15)
        train._learn = lambda past, _c, settings: (people.append({c["start"] for c in past}), lambda x: np.zeros(len(x)))[1]
        train.walk(coins, [0, 1, 2], train.SETTINGS, start=20, step=15, strangers=True)
    finally:
        train._learn = real
    check("pilot: like in real life it only ever learns from the past, and trades every later coin once", [c["start"] for c in traded] == list(range(20, 60)) and len(said) == 40 and seen == [(19, 20), (34, 35), (49, 50)])
    check("pilot: with strangers only, it never learned from anybody it's asked about (but small launches all look the same, so they stay)", people == [set(range(k)) - {0, 10, 20, 30, 40} for k in (20, 35, 50)])
    empty = train.Steps(np.c_[np.full(9, np.nan), np.arange(9.0)])(np.c_[np.full(3, np.nan), np.arange(3.0)])
    check("pilot: a number nobody ever knew doesn't stop the training", (empty[:, 0] == 0).all() and np.isfinite(empty).all())


def _holders(check: Check) -> None:
    m = Memory()
    m.launched("a", "maker", 0.0)
    unit = 1e-3  # lamports per smallest token unit: 1,000 SOL buy 10**15 of them
    m.traded("a", "maker", True, 1.0, 1e12, unit, 5.0, 1.0)
    m.traded("a", "early", True, 1.0, 1e12, unit, 5.0, 2.0)
    m.traded("a", "late", True, 4.0, 2e12, 2 * unit, 20.0, 3.0)
    say = dict(zip(MEMORY, m.about("a", 3.0).tolist(), strict=True))
    m.traded("a", "maker", False, 2.0, 1e12, 2 * unit, 15.0, 4.0)
    sold = dict(zip(MEMORY, m.about("a", 4.0).tolist(), strict=True))
    check("memory: it knows who holds how much, and how much profit they're sitting on", abs(say["held by the biggest"] - 0.5) < 1e-9 and abs(say["creator still holds"] - 0.25) < 1e-9 and abs(say["holders in profit"] - 0.5) < 1e-9
          and abs(say["holders' profit"] - 0.5 * math.log(2)) < 1e-6 and say["share of buyers still in"] == 1.0 and sold["creator still holds"] == 0.0 and abs(sold["share of buyers still in"] - 2 / 3) < 1e-9 and len(m.about("a", 4.0)) == len(MEMORY))


def _senses(check: Check) -> None:
    """The training picks what the pilot looks at, on coins it didn't learn from."""
    rng = np.random.default_rng(2)

    def coins(helps: int | None) -> list[Coin]:
        out = []
        for i in range(160):
            x = rng.normal(size=(30, len(NAMES))).astype(np.float32)
            y = (20 * x[:, helps] if helps is not None else np.zeros(30)) + rng.normal(0, 5, 30)
            out.append({"x": x, "y": y, "target": growth(y), "at": np.arange(30), "start": i, "crash": False, "trades": 40})
        return out

    holder = SENSES["the coin and its holders"][-1]
    blind, real = coins(None), (train._learn, train.SENSES)
    for c in blind:
        c["x"][:, SEEN:] = np.nan
    try:  # small trainings are enough to see that
        train._learn = lambda cs, columns, _seeds, settings: real[0](cs, columns, 1, {**settings, "max_iter": 20, "min_samples_leaf": 60})
        train.SENSES = {k: SENSES[k] for k in ("the coin", "the coin and its holders", "everything")}
        picked, said, tried = train.pick_senses(world := coins(holder), lambda _t: None)
        _, _, without = train.pick_senses(blind, lambda _t: None)
    finally:
        train._learn, train.SENSES = real
    check("pilot: the training finds out by itself what is worth looking at", "holders" in picked or "everything" in picked)
    check("pilot: ...and leaves out what nobody wrote down for these coins", set(without) == {"the coin", "the coin, carefully"} and tried[picked] == max(tried.values()) and abs(train.explained(world, said) - tried[picked]) < 0.01)
    every = [c for columns in SENSES.values() for c in columns]
    check("pilot: every number belongs to a sense, none to two parts of the same one", set(every) == set(range(len(NAMES))) and all(len(set(c)) == len(c) for c in SENSES.values()))
    tables = {"feature": np.array([0, -1, -1]), "limit": np.array([0.0, 0, 0]), "missing_left": np.array([True, False, False]), "left": np.array([1, 0, 0]), "right": np.array([2, 0, 0]), "value": np.array([0, -1.0, 1.0]), "root": np.array([0])}
    x = np.zeros((2, len(NAMES)))
    x[1, holder] = 5.0
    check("pilot: a pilot that only looks at some numbers gets exactly those", Pilot({"level": 0.0, "columns": [holder]}, Trees(tables, 0.0)).edges(x).tolist() == [-1.0, 1.0])
    ours = load()
    check("pilot: the coins it comes with have their memory, and no address is in that file", sum(len(c["memory"]) for c in ours) == sum(len(c["at"]) for c in ours) and ours[0]["memory"].shape[1] == len(MEMORY)
          and set(np.load(train.REMEMBERED).files) == {"rows"} and np.load(train.REMEMBERED)["rows"].dtype == np.float16)


def _account(check: Check) -> None:
    from pilot import account

    still = np.array([_result(40.0, _buy(40.0))])
    one = account.play(np.array([100.0] * 3), 1.0, 0.1)
    poor = account.play(np.array([-90.0] * 200), 0.05, 0.5)
    drawn = account.many(np.array([-90.0, 30.0]), 0.33, 0.1, trades=200)
    check("account: it pays the network for every bet, bets a share, and stops when there's too little left", abs(float(account.outcome(still, 0.02)[0]) / 0.02 - (1 / 1.0125 * 0.9875 - account.NETWORK / 0.02)) < 2e-3 and 1.29 < one["end"] < 1.34 and poor["broke"]
          and poor["played"] < 20 and poor["end"] >= 0 and drawn["typical"] < 0.33 and drawn["broke"] > 0.5 and "no advice" in account.report({"x": {"start": [1], "results": [5.0]}}, 0.33, 0.1))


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
        db.execute("CREATE TABLE positions_ledger (strategy_type TEXT, mint_or_symbol TEXT, closed_ts_ms INTEGER, status TEXT, net_realized_roi_pct REAL, entry_holders_json TEXT)")
        made = int(1000 * pilot.meta.get("made", 0)) + 5000
        db.executemany("INSERT INTO positions_ledger VALUES (?, 'x', ?, ?, ?, ?)", [("pilot", made, "CLOSED_TIME", -10.0, json.dumps({"promise": 1.0, "edge": 0.2}))] * 200 + [("pilot", made, "REVERTED_ENTRY", -99.0, json.dumps({"promise": 1.0}))] * 50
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
            y = 25 * x[:, 0] - 10 + rng.normal(0, 5, 4)
            out.append({"x": x, "y": y, "target": growth(y), "at": np.arange(4), "start": int(time.time()) - 10**6 + i, "crash": False, "trades": 20})
        return out

    def knows(sign: float) -> Pilot:
        """A single tree with one question."""
        tables = {"feature": np.array([0, -1, -1]), "limit": np.array([1.0, 0, 0]), "missing_left": np.array([True, False, False]), "left": np.array([1, 0, 0]), "right": np.array([2, 0, 0]), "value": np.array([0, -sign, sign]), "root": np.array([0])}
        return Pilot({"level": 0.0, "coins": 1, "since": 0, "until": 0, "made": 1}, Trees(tables, 0.0))

    fresh = world(1200)
    clever, clueless = knows(1.0), knows(-1.0)
    better, worse, equal = grow.duel(clueless, clever, fresh), grow.duel(clever, clueless, fresh), grow.duel(clever, clever, fresh)
    check("pilot: in the duel the better one wins, the worse one and an equal one don't", better["sure"] == 1.0 and better["growth"][1] > better["growth"][0] and worse["sure"] == 0.0 and equal["sure"] == 0.0)
    check("pilot: knowing more is enough to win, also if there are hardly any purchases to compare", better["wiser"] == 1.0 and better["knows"][1] > better["knows"][0] and worse["wiser"] == 0.0 and equal["wiser"] == equal["poorer"] == 0.0 and worse["poorer"] == 1.0)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        real = {n: getattr(grow, n) for n in ("prepare", "fit", "collected", "new_coins")}
        rounds = []
        try:
            grow.prepare, grow.collected, grow.new_coins = (lambda c, *_a: c), (lambda _f, _m: fresh), (lambda _f: 9999)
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
