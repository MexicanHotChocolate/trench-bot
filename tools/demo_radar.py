"""Plays recorded coins through the real crash radar, so its screen is alive in the demo without a running bot (tools/demo.py).

The coins are the ones the model never learned from (radar/coins.npz). Their names were never stored, so they are just numbered.
"""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from radar.board import Board
from radar.events import SLOT_S
from radar.train import HERE, SPLIT
from radar.watch import Watch
from streams.graduates import GraduateWatch, _Graduate
from tools.after_report import from_file

SPEED = 3.0  # recorded seconds per real second
AHEAD_S = 600.0  # this much is played at once at the start, so there is something to see
QUIET_S = 90.0  # a coin nobody trades for this long is over
STEP_S = 2.0
EVERY_GRADUATE_S = 80.0  # when they graduated was not stored, so one follows the other
K, X0 = 32_190.0, 30.0  # the curve, in SOL and millions of tokens


class Player:
    def __init__(self) -> None:
        with np.load(HERE / "coins.npz") as z:
            self.d = {k: z[k] for k in z.files}
        self.stops = np.cumsum(self.d["trades"])
        morning = self.d["from_birth"] & (self.d["start"] >= SPLIT) & (self.d["start"] < SPLIT + 4000)
        self.coins = sorted(np.flatnonzero(morning).tolist(), key=lambda i: self.d["start"][i])
        self.graduated = from_file(HERE.parent / "paper" / "graduates.json")
        self.now = 0.0
        self.lock = threading.Lock()
        self.screen: dict[str, Any] = {}
        self._begin()

    def _begin(self) -> None:
        self.now = float(self.d["start"][self.coins[0]])
        self.end = float(self.d["start"][self.coins[-1]]) + 300
        self.board = Board(lambda: self.now)
        self.waiting, self.live = list(self.coins), {}
        self.graduates = GraduateWatch(None, lambda _body: None, lambda: self.now)
        self.shown = [0] * len(self.graduated)

    def _launch(self, i: int) -> None:
        a, n = int(self.stops[i] - self.d["trades"][i]), int(self.d["trades"][i])
        rec = SimpleNamespace(mint=f"recorded-{i}", symbol=f"COIN {i}", name="recorded coin", born_sig="recorded", created_ts=float(self.d["start"][i]), progress=0.0,
                              crowd=SimpleNamespace(missed_pct=lambda: 0.0), radar=Watch(self._wallet(i, 0), 1000))
        slots = 1000 + np.cumsum(self.d["gap"][a:a + n].astype(np.int64))
        times = rec.created_ts + (slots - slots[0]) * SLOT_S
        self.live[i] = {"rec": rec, "a": a, "n": n, "at": 0, "slots": slots, "times": times, "held": {}, "sellers": set(), "crash": int(self.d["before"][i]) if self.d["crash"][i] else None}

    @staticmethod
    def _wallet(coin: int, number: int) -> bytes:
        return coin.to_bytes(8, "little") + number.to_bytes(8, "little") + bytes(16)

    def _trade(self, i: int, c: dict[str, Any]) -> None:
        k, rec = c["a"] + c["at"], c["rec"]
        sol, progress, wallet = float(self.d["sol"][k]), float(self.d["progress"][k]) / 100, self._wallet(i, int(self.d["wallet"][k]))
        before, after = X0 + 0.85 * rec.progress, X0 + 0.85 * progress
        had = c["held"].get(wallet, 0)
        moved = max(1, round(abs(K / before - K / after) * 1e6)) if sol > 0 else max(1, round(had * float(self.d["part"][k]) / 1000))  # the stored share decides
        c["held"][wallet] = had + (moved if sol > 0 else -moved)
        slot = int(c["slots"][c["at"]])
        rec.radar.trade(wallet, sol > 0, abs(sol), moved, slot, progress, int(self.d["app"][k]))
        rec.progress = progress
        self.board.look(rec, slot)
        if c["crash"] is not None and slot == int(c["slots"][c["crash"]]) and sol < 0:
            c["sellers"].add(wallet)
        c["at"] += 1

    def _pools(self) -> None:
        begin = float(self.d["start"][self.coins[0]])
        for k, p in enumerate(self.graduated):
            since, name = begin + k * EVERY_GRADUATE_S, f"graduate-{k}"
            if self.shown[k] == len(p["t"]):
                self.graduates.open.pop(name, None)
            while self.shown[k] < len(p["t"]) and since + p["t"][self.shown[k]] <= self.now:
                g = self.graduates.open.setdefault(name, _Graduate(since, None, f"GRAD {k}", "recorded coin", p["facts"].get("radar_highest")))
                g.saw(int(p["base"][self.shown[k]] * 1e6), int(p["quote"][self.shown[k]] * 1e9), since + p["t"][self.shown[k]])
                self.shown[k] += 1

    async def _step(self) -> None:
        self.now += STEP_S
        while self.waiting and self.d["start"][self.waiting[0]] <= self.now:
            self._launch(self.waiting.pop(0))
        for i, c in list(self.live.items()):
            while c["at"] < c["n"] and c["times"][c["at"]] <= self.now:
                self._trade(i, c)
            crashed = c["crash"] is not None and (c["at"] == c["n"] or c["at"] > c["crash"] and c["slots"][c["at"]] > c["slots"][c["crash"]])
            if crashed:
                self.board.crashed(c["rec"], c["sellers"], int(c["slots"][c["crash"]]))
                del self.live[i]
            elif c["at"] == c["n"] and self.now - c["times"][-1] > QUIET_S:
                (self.board.graduated if c["rec"].progress >= 99 else self.board.gone)(c["rec"])
                del self.live[i]
        self._pools()
        await self.board.think()

    def _show(self) -> None:
        with self.lock:
            self.screen = {**self.board.status(), "graduates": self.graduates.screen(), "ts": time.time(), "age_s": 0}

    async def _run(self) -> None:
        started = self.now
        while self.now < started + AHEAD_S:
            await self._step()
        while True:
            began = time.monotonic()
            await self._step()
            self._show()
            if self.now > self.end:
                self._begin()
            await asyncio.sleep(max(0.05, STEP_S / SPEED - (time.monotonic() - began)))

    def start(self) -> Player:
        threading.Thread(target=lambda: asyncio.run(self._run()), daemon=True, name="recorded coins").start()
        return self

    def view(self, usual: dict[str, Any]) -> dict[str, Any]:
        """What the app gets for its radar view: the recording in place of a running bot."""
        with self.lock:
            screen = dict(self.screen)
        return {**usual, "running": True, "up_s": round(self.now - self.board.since), "screen": screen, "old": False, "behind_s": 0.0, "slow": False, "resting": False, "connected": True, "demo": True}
