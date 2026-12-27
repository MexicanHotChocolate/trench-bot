"""How easily is the radar fooled? A growing share of the person's own trades is replaced by trades that look normal.

For every newer crash coin, each of the person's own trades (creator included) is disguised with a certain chance: amount, pause and program are taken from
a random trade of the same kind (purchase or sale, about as early) in a normal older coin. Everything that follows from the trades (age, totals) is computed
again. The price path is left alone, so this is an approximation. The alarm level stays where it was.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from paper.experiments.common import PAPER, coins, keep
from radar.disguise import disguise, pools
from radar.predict import Radar

SHARES = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
ROUNDS = 4


def run(job: tuple[float, int]) -> tuple[float, float, float]:
    share, seed = job
    old, new = coins()
    rng, radar = np.random.default_rng(seed), Radar.load(PAPER)
    normal = pools([c for c in old if c["born"] and not c["crash"]])
    changed = [disguise(c, normal, share, rng) for c in new if c["crash"] and len(c["ids"]) >= 15]
    highest = np.array([radar.life(c["raw"], every=6)[1].max() for c in changed])
    early = np.array([radar.chance(c["raw"][:30]) for c in changed if len(c["raw"]) >= 30])
    return share, float((highest > radar.alarm).mean()), float(early.mean())


def main() -> None:
    with ProcessPoolExecutor(4) as pool:
        found = list(pool.map(run, [(s, r) for s in SHARES for r in range(ROUNDS if s else 1)]))
    rows = []
    for s in SHARES:
        caught = [f[1] for f in found if f[0] == s]
        rows.append({"share": s, "caught": float(np.mean(caught)), "low": float(np.min(caught)), "high": float(np.max(caught)), "chance_after_30": float(np.mean([f[2] for f in found if f[0] == s]))})
        print(rows[-1])
    keep("disguise", {"rows": rows})


if __name__ == "__main__":
    main()
