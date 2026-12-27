"""What the crash radar thought after every trade of the recorded coins, so that rules can use it without waiting.  python -m playground.precompute"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from radar.predict import Radar
from radar.train import Coin, load

OUT = Path(__file__).parent / "radar.npz"


def think(part: list[Coin]) -> list[tuple[int, np.ndarray]]:
    radar, out = Radar.load(Path(__file__).resolve().parents[1] / "paper" / "frozen.npz"), []  # always the same radar, otherwise the scores of old rules would change
    for c in part:
        said = np.zeros(len(c["raw"]), np.uint16)
        at, chance = radar.life(c["raw"])
        for a, b, p in zip(at, [*at[1:], len(said) + 1], chance, strict=True):
            said[a - 1:b - 1] = round(10_000 * float(p))  # known after trade number a, and until the next opinion
        out.append((c["row"], said))
    return out


def main() -> None:
    coins = [c for c in load() if c["born"]]
    with ProcessPoolExecutor(3) as pool:
        rows = dict(r for part in pool.map(think, [coins[i::12] for i in range(12)]) for r in part)
    order = sorted(rows)
    np.savez_compressed(OUT, coin=np.array(order, np.int32), trades=np.array([len(rows[k]) for k in order], np.int32), chance=np.concatenate([rows[k] for k in order]))
    print(f"{len(order)} coins, {OUT.stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    main()
