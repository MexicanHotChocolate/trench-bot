"""A whole extra day: 10,537 launches of October 15, 2026.  python start.py train --more   or   python start.py exam MY_BOT.py --more

The 612 launches in here come from a few hours in December, and an AI can learn a few hours by heart. This day is two months older, with other people and other
recipes. In the exam it's a second day that a bot has to win on. It's one file of about 15 MB in the release, so it only gets downloaded if you ask for it, and only once.

It's made from the free day of pumpdata.fun (https://huggingface.co/datasets/pumpdatafun/pump-fun-trades-sample, CC BY 4.0) with tools/past_day.py. No address
is in there, wallets are only numbers inside of their coin. python -m road.more FOLDER builds the file again from that day.
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "launches" / "october_15.npz"
FROM = "https://github.com/MexicanHotChocolate/trench-bot/releases/download/v1.1.0/october_15.npz"
SHA256, SIZE_MB = "f425ad717d58203095456a83ad357d1f8665fa2495c8811fea01b9aab87ac39b", 15
LEAST = 12  # trades. Launches with fewer say nothing


def there() -> bool:
    return FILE.exists() and hashlib.sha256(FILE.read_bytes()).hexdigest() == SHA256


def fetch(say: Callable[[str], None] = print) -> None:
    """Downloads it once. A broken or changed file never gets used."""
    if there():
        return
    say(f"Downloading 10,537 more launches ({SIZE_MB} MB, only this once) ...")
    FILE.parent.mkdir(parents=True, exist_ok=True)
    part = FILE.with_suffix(".part")
    with urllib.request.urlopen(FROM, timeout=60) as answer, part.open("wb") as f:
        while block := answer.read(1 << 20):
            f.write(block)
    if hashlib.sha256(part.read_bytes()).hexdigest() != SHA256:
        raise OSError("the downloaded file isn't the one I uploaded, so I'm not using it. Try again later")
    part.replace(FILE)


def ask() -> bool:
    """Is it there, or may I get it? Says no if nobody answers."""
    try:
        if not there() and not input(f"That needs one download of {SIZE_MB} MB. OK? [y/n] ").strip().lower().startswith("y"):
            return False
    except EOFError:
        print("\nNobody said yes, so I'm not downloading it.")
        return False
    fetch()
    return True


def launches(file: Path = FILE) -> Iterator[dict[str, Any]]:
    """One after the other, in the same form as playground.engine.recordings()."""
    with np.load(file) as z:
        d = {k: z[k] for k in z.files}
    for i, end in enumerate(np.cumsum(d["trades"]).tolist()):
        a = slice(end - int(d["trades"][i]), end)
        yield {"number": 100_000 + i, "start": int(d["start"][i]), "slot": np.cumsum(d["gap"][a].astype(np.int64)).tolist(), "wallet": d["wallet"][a].tolist(), "sol": d["sol"][a].astype(float).tolist(),
               "progress": (d["progress"][a] / 100).tolist(), "chance": (d["chance"][a] / 10_000).tolist(), "crash": int(d["before"][i]) if d["crash"][i] else None}


def raw_of(d: dict[str, np.ndarray], i: int) -> np.ndarray:
    """The ten raw numbers of every trade of coin ``i``, the way the radar wants them."""
    from radar.events import raw_trades

    end = int(d["trades"][:i + 1].sum())
    a = slice(end - int(d["trades"][i]), end)
    return raw_trades(d["wallet"][a], d["sol"][a], d["gap"][a].astype(float), d["part"][a] / 1000, d["progress"][a] / 100, np.zeros(a.stop - a.start))


def _think(job: list[tuple[int, np.ndarray]]) -> list[tuple[int, np.ndarray]]:
    """What the frozen radar thought after every trade, as for the launches in the playground (playground/precompute.py)."""
    from radar.predict import Radar

    radar, out = Radar.load(ROOT / "paper" / "frozen.npz"), []
    for i, raw in job:
        said = np.zeros(len(raw), np.uint16)
        at, chance = radar.life(raw)
        for a, b, p in zip(at, [*at[1:], len(raw) + 1], chance, strict=True):
            said[a - 1:b - 1] = round(10_000 * float(p))
        out.append((i, said))
    return out


def build(folder: Path, out: Path, workers: int = max(2, (os.cpu_count() or 4) - 4)) -> int:
    """``folder``: a day that tools/past_day.py has turned into coins."""
    from radar.collect import read

    d = read(sorted((folder / "coins").glob("coins_*.npz")))
    end = np.cumsum(d["trades"])
    keep = np.flatnonzero((d["trades"] >= LEAST) & d["from_birth"])
    keep = keep[np.argsort(d["start"][keep], kind="stable")]
    part = {int(i): slice(int(end[i] - d["trades"][i]), int(end[i])) for i in keep}
    raw = [(i, raw_of(d, i)) for i in part]
    with ProcessPoolExecutor(workers) as pool:
        said = dict(row for rows in pool.map(_think, [raw[k::200] for k in range(200)]) for row in rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        np.savez_compressed(f, **{k: d[k][keep] for k in ("trades", "before", "crash", "start")}, **{k: np.concatenate([d[k][a] for a in part.values()]) for k in ("wallet", "sol", "gap", "progress")},
                            chance=np.concatenate([said[i] for i in part]))
    return len(keep)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    print(f"{build(Path(sys.argv[1]), FILE):,} launches, {FILE.stat().st_size / 1e6:.1f} MB, sha256 {hashlib.sha256(FILE.read_bytes()).hexdigest()}")
