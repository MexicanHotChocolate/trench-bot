"""The script that checks the predictions must work on the day it is needed. Called by tests/offline_checks.py."""

from __future__ import annotations

import contextlib
import io
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np


def check_predictions(check: Callable[[str, bool], None]) -> None:
    import radar.watch as watch
    from paper.experiments import future
    from radar.collect import read
    from radar.train import HERE, SPLIT

    z = read([HERE / "coins.npz"])
    stops, late = np.cumsum(z["trades"]), np.flatnonzero(z["from_birth"] & (z["start"] >= SPLIT))
    late = np.array([i for i in late if z["crash"][i] or i % 5 == 0])
    trades = ("wallet", "sol", "gap", "part", "progress", "app")
    old = (watch.HOME, future.SINCE, future.ENOUGH)

    def run() -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            future.main()
        return out.getvalue()

    with tempfile.TemporaryDirectory() as folder:
        now = int(time.time()) - 10 * 3600
        coins = {k: np.concatenate([v[stops[i] - z["trades"][i]:stops[i]] for i in late]) if k in trades else v[late] for k, v in z.items()}
        coins["start"] = now + np.arange(len(late))  # as if the bot had just collected them
        np.savez_compressed(Path(folder) / "coins_1.npz", **coins)
        watch.HOME, future.SINCE = Path(folder), now - 1
        try:
            early = run()
            future.ENOUGH = 40
            verdict = run()
        finally:
            watch.HOME, future.SINCE, future.ENOUGH = old
    counted = int((coins["crash"] & (coins["start"] <= np.sort(coins["start"][coins["crash"]])[39])).sum())
    check("predictions: no verdict before the 100th crash, then one about exactly those crashes, with every claim answered",
          "44 of 100 crashes so far" in early and "came true" not in early and counted == 40 and "40 crashes and" in verdict and all(f"{n}." in verdict for n in (1, 2, 3, 4)) and "Proven wrong" in verdict
          and ("can't be checked: 5" in verdict or "5. Crashes" in verdict))
