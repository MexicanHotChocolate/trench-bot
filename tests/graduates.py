"""The pools of graduated coins (streams/graduates.py) and the report about them (tools/after_report.py). Called by tests/offline_checks.py."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from solders.pubkey import Pubkey

import streams.graduates as graduates
from chain.pump_amm import canonical_pool
from db.schema import init_db
from tools.after_report import (
    LEAST,
    LEAST_RIDES,
    SINCE,
    WATCH_S,
    average,
    from_database,
    hold,
    judge,
    pools,
    rides,
    signs,
    words,
)


class _Rpc:
    """A chain with pools in it. Counts the requests."""

    def __init__(self, landed: Callable[[Pubkey], bool]) -> None:
        self.asked: list[int] = []
        self.landed, self.left, self.broken = landed, 10_000.0, False
        self.budget = SimpleNamespace(allowed=lambda _who, credits: self.left >= credits)

    async def get_multiple_accounts(self, addresses: list[Pubkey], *, subsystem: str) -> tuple[int, list[Any]]:
        self.asked.append(len(addresses))
        if self.broken:
            raise RuntimeError("no answer")
        out = []
        for a in addresses:
            if bytes(a)[:1] == b"\xee":  # a pool's own token account: the balance is in its address
                out.append(SimpleNamespace(data=bytes(64) + bytes(a)[1:9] + bytes(93)))
            else:
                out.append(SimpleNamespace(data=bytes(a), owner=graduates.PUMP_AMM_PROGRAM_ID) if self.landed(a) else None)
        return 77, out


def _vault(amount: int) -> Pubkey:
    return Pubkey.from_bytes(b"\xee" + amount.to_bytes(8, "little") + bytes(23))


def check_graduates(check: Callable[[str, bool], None]) -> None:
    acct = SimpleNamespace(data=bytes(64) + (68_757_375_297).to_bytes(8, "little") + bytes(93))
    amount = graduates.token_amount
    check("graduates: token balances parse (u64 at byte 64), short or missing accounts give None",
          amount(acct) == 68_757_375_297 and amount(SimpleNamespace(data=bytes(40))) is None and amount(None) is None)
    now, told, late = [1000.0], [], set()
    mints = [Pubkey.from_bytes(bytes([k + 1]) * 32) for k in range(60)]
    rpc = _Rpc(lambda a: a not in late)
    real = graduates.AmmPool
    graduates.AmmPool = SimpleNamespace(decode=lambda _a, _d: SimpleNamespace(pool_base_token_account=_vault(200 * 10**12), pool_quote_token_account=_vault(80 * 10**9)))  # type: ignore[assignment,misc]
    try:
        watch = graduates.GraduateWatch(rpc, told.append, lambda: now[0])
        added = [watch.add(m, 1000.0) for m in mints]
        late.add(watch.open[mints[0]].address)  # its migration never lands

        def look(at: float) -> int:
            now[0] = at
            return asyncio.run(watch.look())

        first, second = look(1005.0), look(1030.0)
        check("graduates: 50 pools are read together in one request, and no more than fit into it",
              sum(added) == 50 and rpc.asked == [50, 99] and first == 0 and second == 49 and not watch.add(mints[1], 1000.0))
        check("graduates: what is published is what the replay and the report read", told[0] == {"mint": str(mints[1]), "grad_ts": 1000.0, "t_rel": 30, "ts": 1030.0, "slot": 77, "base": 200 * 10**12, "quote": 80 * 10**9})
        rpc.left = 100.0
        poor = look(1060.0), len(rpc.asked)
        rpc.left = 10_000.0
        look(1000.0 + graduates.NO_POOL_S + 1)
        without = mints[0] not in watch.open and len(watch.open) == 49
        look(1000.0 + graduates.WATCH_S + 1)
        check("graduates: they leave the curve poller its requests, give up on coins without a pool, and stop after 20 minutes",
              poor == (0, 2) and without and not watch.open and not watch.add(mints[2], 1000.0))

        good = graduates.AmmPool.decode

        def strange(address: Pubkey, data: bytes) -> Any:
            if address == canonical_pool(mints[5]):
                raise ValueError("not a pool")
            return good(address, data)

        now[0] = 3000.0
        graduates.AmmPool = SimpleNamespace(decode=strange)  # type: ignore[assignment,misc]
        for m in mints[4:7]:
            watch.add(m, 3000.0, "SYMBOL THAT IS LONG", "name", 0.8)
        look(3005.0)
        read = look(3030.0)
        shown = watch.screen()
        check("graduates: one pool that cannot be read does not cost the others their look, and the app gets what it shows",
              read == 2 and len(shown) == 2 and shown[0]["symbol"] == "SYMBOL THAT IS L" and shown[0]["sol"] == 80.0 and shown[0]["change"] == 0.0 and shown[0]["rang"] is True and shown[0]["emptied_s"] is None)
        fast, slow = watch.open[mints[4]], watch.open[mints[6]]
        fast.saw(700 * 10**12, 20 * 10**9, 3060.0)
        slow.saw(700 * 10**12, 20 * 10**9, 3300.0)  # nobody looked for four and a half minutes: that can have been a slow decline
        check("graduates: emptied means that most of the SOL is gone between two looks, not over a hole", fast.emptied == 3060.0 and slow.emptied is None)
        watch.open.clear()

        async def two_loops() -> tuple[int, bool]:
            now[0], rpc.asked[:] = 5000.0, []
            rpc.broken = True
            watch.add(mints[3], 5000.0)
            jobs = [asyncio.create_task(watch.run()) for _ in range(3)]
            await asyncio.sleep(0.05)
            alive, reads = not jobs[0].done() and watch.running, len(rpc.asked)
            for j in jobs:
                j.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            return reads, alive

        reads, alive = asyncio.run(two_loops())
        check("graduates: only one loop reads, however many coins graduate, and a failed read does not stop it", reads == 1 and alive and not watch.running)
    finally:
        graduates.AmmPool = real  # type: ignore[misc]
    _report(check)


def _market(rng: np.random.Generator, coins: int, share: float, when: Callable[[], float]) -> list[tuple[str, float, float, float]]:
    """Pools that wander around, and a share of them is emptied at the minute ``when`` says."""
    rows = []
    for c in range(coins):
        quote, base, end = 80.0, 200e6, 60 * when() if rng.random() < share else 1e9
        for t in range(20, 1200, 30):
            if t >= end:
                base, quote, end = base * quote / 3.0, 3.0, 1e9
            move = np.exp(rng.normal(0, 0.03))
            quote, base = quote * move, base / move
            rows.append((f"coin{c}", t, base * 1e6, quote * 1e9))
    return rows


def _report(check: Callable[[str, bool], None]) -> None:
    rng = np.random.default_rng(3)
    clock, anytime = (judge(pools(_market(rng, 300, 0.25, lambda span=span: rng.uniform(*span)))) for span in ((4.6, 7.9), (0.5, 14.5)))
    check("after graduation: a real window is found, and crashes at any time are not mistaken for one",
          clock["luck"] < 1e-6 and "is real" in words(clock) and anytime["luck"] > 0.01 and "does not show up" in words(anytime) and abs(clock["emptied"] / LEAST - 0.25) < 0.1)
    false = sum(judge(pools(_market(rng, 200, 0.25, lambda: rng.uniform(0.5, 14.5))))["luck"] < 0.01 for _ in range(60))
    check("after graduation: without a window the report says there is one in about 1 of 100 cases, as promised", false <= 3)
    flat = [("a", t, 200e12, 80e9) for t in range(20, 1200, 30)]
    empty = [("b", t, 200e12, 2e9) for t in range(20, 1200, 30)]
    late = [("c", t, 200e12, 80e9) for t in range(300, 1200, 30)]
    gap = [("d", 20, 200e12, 80e9), ("d", 700, 1e15, 9e9)]
    seen = pools(flat + empty + late + gap)
    fees = 100 * ((0.1 * 0.988**2 - 0.0005) / 0.1005 - 1)
    check("after graduation: tiny pools, pools found late and holes in the data are no crashes, and an unchanged price costs just the fees",
          len(seen) == 2 and all(p["gone"] is None for p in seen) and abs(hold(seen[0], 3, 9) - fees) < 0.01 and hold(seen[1], 3, 14) is None)
    _facts(check, rng)
    check("after graduation: with few coins it says so", judge(seen) is None and "20 to say anything" in words(None, 2) and "Too early" in words(judge(pools(_market(rng, 60, 0.3, lambda: 6.0))))
          and average([1.0, 1.0, 1.0])["mean"] == 1.0)


def _facts(check: Callable[[str, bool], None], rng: np.random.Generator) -> None:
    """The way of a coin from the market process into the report, and the two questions that need its facts."""
    crowd = {"born": True, "traders": 477, "holders": 300, "top_pct": 2.0, "top10_pct": 12.7, "early_pct": 5.0, "sellers_pct": 20.0, "creator_pct": 0.0}
    radar = SimpleNamespace(rows=[(1.0, 0.2), (0.0, 9.0), (1.0, 0.4)], highest=0.11)  # (its own number is not the one that counts)
    coin = SimpleNamespace(crowd=SimpleNamespace(read=lambda: crowd), born_sig="x", created_ts=100.0, radar=radar)
    known, unsure = graduates.facts(coin, 0.8431, 245.0), graduates.facts(coin, None, 245.0)
    late = SimpleNamespace(crowd=None, born_sig="x", created_ts=100.0, radar=None)
    hole = SimpleNamespace(crowd=SimpleNamespace(read=lambda: crowd | {"born": False}), born_sig="x", created_ts=100.0, radar=radar)
    check("graduates: what a coin looked like is written down, but only if the bot followed it from its birth",
          known is not None and known["wallets"] == 477 and known["buy_sol"] == 0.3 and known["radar_highest"] == 0.8431 and known["age_s"] == 145
          and unsure is not None and unsure["radar_highest"] is None and graduates.facts(late, 0.5, 1.0) is None and graduates.facts(hole, 0.5, 1.0) is None)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = Path(folder) / "t.sqlite3"
        init_db(path)
        db = sqlite3.connect(path)
        for c in range(260):  # the later a coin graduates, the smaller its name: the order of the names must not matter
            start, bad = SINCE + 60 * c - (10**6 if c < 10 else 0), c % 4 == 0
            quote, base = 80.0, 200e6
            for t in range(20, 1200, 30):
                if bad and t == 380:
                    base, quote = base * quote / 3.0, 3.0
                step = np.exp(rng.normal(0.02 if bad and t < 240 else 0.0, 0.01))
                quote, base = quote * step, base / step
                db.execute("INSERT INTO grad_samples (mint, grad_ts, t_rel, ts, slot, base_reserve, quote_reserve) VALUES (?,?,?,?,?,?,?)", (f"coin{999 - c}", start, t, start + t, 1, int(base * 1e6), int(quote * 1e9)))
            if c % 5 == 0:  # its creator bought the whole curve, so it had no life before
                db.execute("INSERT INTO grad_facts VALUES (?,?,?)", (f"coin{999 - c}", start, json.dumps({"radar_highest": None, "wallets": 1, "top10_pct": 79.3})))
            elif c % 5 < 4:  # (some coins were not followed from their birth)
                db.execute("INSERT INTO grad_facts VALUES (?,?,?)", (f"coin{999 - c}", start, json.dumps({"radar_highest": 0.8 if bad else 0.05, "wallets": int(rng.integers(50, 500)), "top10_pct": None})))
        now = SINCE + 60 * 259 + WATCH_S  # the last coin's time is just over
        for name, age in (("just graduated", 400), ("nearly done", 1190)):
            db.executemany("INSERT INTO grad_samples (mint, grad_ts, t_rel, ts, slot, base_reserve, quote_reserve) VALUES (?,?,?,?,?,?,?)", [(name, now - age, t, now - age + t, 1, 200 * 10**12, 80 * 10**9) for t in range(20, age + 1, 10)])
        db.commit()
        db.close()
        coins = from_database(path)
        r = judge(coins)
    check("after graduation: only coins from after the predictions count, in the order in which they graduated, and the verdict is about the first ones",
          len(coins) == 250 and coins[0]["mint"] == "coin989" and r["coins"] == LEAST and r["later"] == 50 and words(r).startswith("The first 200"))
    radar_says, wallets = r["signs"]["radar_highest"], r["signs"]["wallets"]
    check("after graduation: a sign that really shows the danger is found, chance is not, and missing facts are left out",
          radar_says["score"] == 1.0 and radar_says["luck"] < 0.001 and radar_says["rang_emptied"] == radar_says["emptied"] and radar_says["rang_other"] == 0 and abs(wallets["score"] - 0.5) < 0.2 and wallets["coins"] == radar_says["coins"] and "top10_pct" not in r["signs"])
    x = r["rides"]
    check("after graduation: riding the coins that rang is counted apart from the others, and says itself when it is too early",
          x["rang"]["mean"] > 15 and x["rang"]["won"] > 0.9 and x["silent"]["mean"] < 0 and f"Too early: {x['rang']['n']} of {LEAST_RIDES}" in words(r))
    check("after graduation: without facts there are no such answers", signs(pools(_market(rng, 30, 0.3, lambda: 6.0))) == {} and rides([]) == {})
