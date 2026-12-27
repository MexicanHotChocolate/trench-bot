"""Bugs that were found by trying to break the crash radar, so they can't come back. Called by tests/offline_checks.py."""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from radar import grow, predict, watch
from radar.collect import PER_TRADE, Collector, pack, read
from radar.disguise import disguise, pools, restyle
from radar.predict import Radar
from radar.train import SPLIT, load


def check_old_bugs(check: Callable[[str, bool], None]) -> None:
    rng = np.random.default_rng(5)
    story = [(bytes([int(rng.integers(1, 40))]) * 32, True, 0.1 + n / 50, 1000 + n, 500 + n // 2, 20 + n / 9, n % 9) for n in range(60)]
    told, mixed = watch.Watch(b"c" * 32, 498), watch.Watch(b"c" * 32, 498)
    for t in story:
        told.trade(*t)
    for t in [*story[:20], *story[30:44], *story[20:30], *story[44:]]:  # one server was some blocks behind for a while
        mixed.trade(*t)
    wrong = mixed.rows != told.rows
    mixed.settle()
    check("crash radar: trades that arrive late are put back into the order of the chain", wrong and mixed.rows == told.rows and mixed.slots == told.slots and mixed.wallets == told.wallets)

    early = watch.Watch(b"c" * 32, 499)
    for t in story[:20]:
        early.trade(*t)
    early.whole = True
    holes = watch.Watch(b"c" * 32, 499)
    for t in story:
        holes.trade(*t)
    with tempfile.TemporaryDirectory() as folder:
        home = Path(folder)
        shelf = Collector(home)
        refused = not shelf.over(holes, 515)
        holes.whole = True  # later its trades add up again
        check("crash radar: a crash that came too early or has a hole in its trades is not saved as a normal coin later",
              not shelf.over(early, 502) and not shelf.over(early) and refused and not shelf.over(holes) and not shelf.coins)

        everything = load()
        with np.load(Path(watch.__file__).with_name("coins.npz")) as z:
            d = {k: z[k] for k in z.files}
            d.setdefault("star", np.zeros(len(d["wallet"]), np.uint8))
        stops, late = np.cumsum(d["trades"]), np.flatnonzero(d["start"] >= SPLIT)
        examples = [{**{k: d[k][stops[i] - d["trades"][i]:stops[i]] for k in PER_TRADE}, **{k: d[k][i] for k in ("trades", "before", "crash", "from_birth", "crew", "start")}}
                    for i in late if d["crash"][i] or d["trades"][i] > 25 and i % 6 == 0]
        for n in range(3):
            np.savez_compressed(home / f"coins_2026_{n}.npz", **pack(examples[n::3]))
        whole = (home / "coins_2026_0.npz").read_bytes()
        (home / "coins_2026_8.npz").write_bytes(whole[:len(whole) // 2])  # a power cut
        (home / "coins_2026_9.npz").write_bytes(b"")
        crashes = sum(bool(e["crash"]) for e in examples)
        check("crash radar: files cut off by a power failure are skipped, everywhere", grow.new_crashes(home) == crashes and len(read(sorted(home.glob("coins_*.npz")))["trades"]) == len(examples))

        locked, real_load = home / "coins_2026_1.npz", np.load
        grow._read_crash_times.cache_clear()
        np.load = lambda path, *a, **k: (_ for _ in ()).throw(PermissionError("a virus scanner has it")) if Path(path) == locked else real_load(path, *a, **k)
        try:
            meanwhile = grow.new_crashes(home)
        finally:
            np.load = real_load
        check("crash radar: a file that can't be read for a moment counts again afterwards", 0 < meanwhile < crashes and grow.new_crashes(home) == crashes)

        model, old_home, old_state = Radar.load(), watch.HOME, (watch._radar, watch._loaded)
        (home / "weights.npz").write_bytes(whole[:5000])
        watch.HOME, watch._radar, watch._loaded = home, None, (-1.0, 0.0)
        fallback = watch.radar()
        watch.HOME, (watch._radar, watch._loaded) = old_home, old_state
        check("crash radar: with damaged weights of its own the bot goes on with the model it came with", fallback is not None and fallback.meta["alarm"] == model.meta["alarm"])

        (home / grow.HISTORY).write_text(json.dumps([{"until": int(time.time() + 9e6)}]), encoding="utf-8")  # a round ran while the clock was ahead
        after_round = grow.new_crashes(home)
        (home / grow.HISTORY).unlink()
        np.savez_compressed(home / "coins_2099.npz", **pack([{**e, "start": int(time.time() + 9e6)} for e in examples if e["crash"]][:9]))  # and so were some coins saved
        after_coins = grow.new_crashes(home)
        (home / "coins_2099.npz").rename(home / "from_the_future.npz")
        check("crash radar: a wrong clock can neither stop it from learning nor make it learn all the time", after_round == crashes and after_coins == crashes)

        real_life, lives = Radar.life, {}

        def quick_life(self: Radar, raw: np.ndarray, every: int = 3) -> tuple[np.ndarray, np.ndarray]:
            """All models here have the same nets, so each coin is only looked at once, and not after every third trade."""
            coin = raw.tobytes()
            if coin not in lives:
                lives[coin] = real_life(self, raw, 60)
            return lives[coin]

        Radar.life = quick_life
        real_fit, real_choose = grow.fit, grow.choose
        grow.fit = lambda *a, **k: (model.meta, model.nets)  # a new model that is no better
        try:
            result = grow.grow(home, [c for c in everything if c["start"] < SPLIT], say=lambda text: None, workers=1)
        finally:
            grow.fit, grow.choose = real_fit, real_choose
        renewed = Radar.load(home / "weights.npz")
        in_use = Radar.newest(home)
        (home / grow.HISTORY).unlink()
        real_duel, real_caught, answers = grow.duel, grow.caught, iter((0.8, 0.7))
        grow.fit, grow.duel, grow.caught = lambda *a, **k: (model.meta, model.nets), lambda *a: (0.90, 0.95, 1.0), lambda *a: next(answers)
        try:
            quieter = grow.grow(home, [c for c in everything if c["start"] < SPLIT], say=lambda text: None, workers=1)
        finally:
            grow.fit, grow.duel, grow.caught = real_fit, real_duel, real_caught
        check("crash radar: a new model that sorts coins better but warns less often does not take over", quieter["caught"] == [0.8, 0.7] and not quieter["used"] and not Radar.newest(home).own)
        real_stamp, predict.shipped_stamp = predict.shipped_stamp, lambda: "a better model came with an update"
        updated = Radar.newest(home)
        grow.fit, grow.shipped_stamp = lambda *a, **k: (model.meta, model.nets), predict.shipped_stamp
        (home / grow.HISTORY).unlink()
        try:
            grow.grow(home, [c for c in everything if c["start"] < SPLIT], say=lambda text: None, workers=1)  # the better model wins its first round here
        finally:
            grow.fit = real_fit
        Radar.life = real_life
        still_shipped = not Radar.newest(home).own
        predict.shipped_stamp = grow.shipped_stamp = real_stamp
        check("crash radar: that stays so after a round of training that changes nothing", still_shipped)
        check("crash radar: a copy with a renewed promise does not hide a better model that comes with an update",
              not in_use.own and in_use.meta == renewed.meta and renewed.meta["promised_on"] != model.meta["promised_on"] and updated.meta["promised_on"] == model.meta["promised_on"])
        check("crash radar: when the old model stays, its promise about false alarms is still renewed with the newest coins",
              result is not None and not result["used"] and renewed.meta["promised_on"] != model.meta["promised_on"] and result["until"] <= time.time())

    crash = next(c for c in everything if c["crash"] and c["born"] and len(c["raw"]) > 60)
    normal = pools([c for c in everything if c["born"] and not c["crash"]][:200])
    hidden = [disguise(crash, normal, 1.0, np.random.default_rng(s)) for s in range(12)]
    changed = [restyle(crash, np.random.default_rng(s)) for s in range(12)]
    check("crash radar: a disguised crash has no pause before its launch, and a made-up recipe keeps the number of trades and stays on the curve",
          all(h["raw"][0, 2] == crash["raw"][0, 2] for h in hidden) and all(len(c["raw"]) == len(crash["raw"]) and 0 <= c["raw"][:, 5].min() and c["raw"][:, 5].max() <= 99 for c in changed)
          and len({round(float(c["raw"][0, 1]), 3) for c in changed}) > 8)
