"""Can the radar be made harder to fool by showing it disguised crashes while it learns? Older coins only: learned on three blocks, judged on the fourth,
as they are and with half of the person's own trades disguised. The disguise for judging uses other normal coins than the one for learning.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from paper.experiments.common import coins, keep
from paper.experiments.lab import Settings, crash_score, teach
from radar.disguise import disguise, pools, vaccine
from radar.train import BLOCKS


def run(job: tuple[bool, int, int]) -> tuple[bool, list[float]]:
    shot, block, seed = job
    old, _ = coins()
    rng = np.random.default_rng(seed)
    learn, held = [c for c in old if c["block"] != block], [c for c in old if c["block"] == block]
    net = teach(learn + vaccine(learn, rng) if shot else learn, seed * 10 + block, Settings())
    other = pools([c for c in held if c["born"] and not c["crash"]])
    hidden = [disguise(c, other, 0.5, np.random.default_rng(99)) if c["crash"] else c for c in held]
    return shot, [float(np.mean(crash_score(net, group))) for group in (held, hidden)]


def main() -> None:
    with ProcessPoolExecutor(5) as pool:
        found = list(pool.map(run, [(shot, b, s) for s in (1, 2) for shot in (False, True) for b in range(BLOCKS)]))
    result = {}
    for shot in (False, True):
        clean, hidden = np.mean([f[1] for f in found if f[0] == shot], 0)
        result["vaccinated" if shot else "as it is"] = {"clean": float(clean), "half_disguised": float(hidden)}
        print(f"{'vaccinated' if shot else 'as it is':12} crashes as they are {clean:.3f}, half disguised {hidden:.3f}", flush=True)

    keep("vaccine", result)


if __name__ == "__main__":
    main()
