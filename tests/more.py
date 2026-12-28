"""road/more.py: the extra day comes in the same form as the launches that are in here, a broken download never gets used, and nothing gets downloaded without a yes. Called by tests/offline_checks.py."""

from __future__ import annotations

import builtins
import contextlib
import hashlib
import io
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from playground import engine
from radar.predict import Radar
from road import learn, more

Check = Callable[[str, bool], None]


def check_more(check: Check) -> None:
    whole = {c["number"]: c for c in engine.recordings()}
    with np.load(engine.COINS) as z:
        d = {k: z[k] for k in z.files}
    d["app"] = np.zeros_like(d["app"])  # nobody knows the app for a past day
    few = [i for i in np.flatnonzero(d["from_birth"] & (d["trades"] >= more.LEAST) & (d["trades"] < 300)).tolist()][:6]
    end = np.cumsum(d["trades"])
    own = {k: d[k][few] for k in ("trades", "before", "crash", "start", "from_birth")} | {k: np.concatenate([d[k][end[i] - d["trades"][i]:end[i]] for i in few]) for k in ("wallet", "sol", "gap", "part", "progress", "app")}
    real, asked = (more.FILE, more.FROM, more.SHA256, builtins.input), []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        (folder / "day" / "coins").mkdir(parents=True)
        np.savez(folder / "day" / "coins" / "coins_000.npz", **own)
        made = folder / "made.npz"
        try:
            count = more.build(folder / "day", made, workers=2)
            read = list(more.launches(made))
            by_start = sorted((whole[i] for i in few), key=lambda c: c["start"])
            same = count == len(read) == 6 and all(a[k] == b[k] for a, b in zip(read, by_start, strict=True) for k in ("slot", "wallet", "crash", "start")) and all(np.allclose(a[k], b[k]) for a, b in zip(read, by_start, strict=True) for k in ("sol", "progress"))
            raw = more.raw_of(own, 0)
            at, chance = Radar.load(more.ROOT / "paper" / "frozen.npz").life(raw)
            first = next(c for c in read if c["start"] == int(own["start"][0]) and len(c["slot"]) == len(raw))
            says = all(abs(first["chance"][n - 1] - p) < 1e-3 for n, p in zip(at.tolist(), chance.tolist(), strict=True))

            more.FILE, more.FROM, more.SHA256 = folder / "got" / "x.npz", made.as_uri(), hashlib.sha256(made.read_bytes()).hexdigest()
            more.fetch(lambda _: None)
            got = more.there()
            more.FILE.write_bytes(b"cut off")
            noticed = not more.there()
            more.SHA256 = "0" * 64
            refused = False
            try:
                more.fetch(lambda _: None)
            except OSError:
                refused = not more.there()
            builtins.input = lambda question: (asked.append(question), "n")[1]
            mine = folder / "ai.py"
            shutil.copyfile(learn.EXAMPLE, mine)
            with contextlib.redirect_stdout(io.StringIO()):
                no = learn.main([str(mine), "--more"])
        finally:
            more.FILE, more.FROM, more.SHA256, builtins.input = real
        trained = learn.train(mine, lambda _: None, extra=read)
    check("more: a past day becomes launches just like the ones in the playground, and the radar says the same about them", same and says)
    check("more: it downloads once, notices a broken file and never uses a changed one", got and noticed and refused)
    check("more: nothing gets downloaded without a yes", no == 0 and len(asked) == 1 and "MB" in asked[0] and not learn.trained(mine).exists())
    check("more: an AI really learns from the extra launches", trained["coins"] == 612 + 6)
