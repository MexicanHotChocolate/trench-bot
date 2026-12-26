"""Size, training without labels, the question about wallets: what does the radar need? Single nets, learned on three blocks of the older coins, judged on
the fourth, two runs each.  python -m paper.experiments.variants [name]  (some 20 minutes for all)
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from paper.experiments.common import RESULTS, coins
from paper.experiments.lab import Settings, crash_score, teach
from radar.train import BLOCKS

VARIANTS = {"small": Settings(32, guessing=300, steps=200), "middle": Settings(guessing=300, steps=200), "large": Settings(128, guessing=300, steps=200), "middle, longer (the radar)": Settings(),
            "without guessing trades first": Settings(guessing=0), "without the wallet question": Settings(wallet_share=0.0), "three layers": Settings(layers=3), "no attention, only averages": Settings(attention=False),
            "no attention, no order": Settings(attention=False, place=False), "attention, no order": Settings(place=False)}


def run(job: tuple[str, int, int]) -> list[float]:
    name, block, seed = job
    old, _ = coins()
    net = teach([c for c in old if c["block"] != block], seed * 10 + block, VARIANTS[name])
    return crash_score(net, [c for c in old if c["block"] == block])


def main() -> None:
    names = sys.argv[1:] or list(VARIANTS)
    table = json.loads((RESULTS / "variants.json").read_text(encoding="utf-8")) if (RESULTS / "variants.json").exists() else {}
    with ProcessPoolExecutor(5) as pool:
        for name in names:
            found = np.array(list(pool.map(run, [(name, b, s) for s in (1, 2) for b in range(BLOCKS)])))
            table[name] = {"score": float(found.mean()), "moments": found.mean(0).tolist(), "runs": len(found)}
            (RESULTS / "variants.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
            print(f"{name:32} {found.mean():.3f}   by moment " + " ".join(f"{v:.3f}" for v in found.mean(0)), flush=True)


if __name__ == "__main__":
    main()
