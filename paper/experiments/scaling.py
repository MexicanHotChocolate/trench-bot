"""How the loss for guessing the next trade falls with the size of the net and the number of trades. No labels. One run each, 900 steps.

Prints one line per run. The crash scores in the same figure come from variants.py.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from paper.experiments.common import coins
from paper.experiments.lab import guess_trades, new_net
from radar.events import INPUTS
from radar.model import Transformer, softmax
from radar.train import LENGTH, Coin

RUNS = [(8, 1, 1.0), (16, 2, 1.0), (32, 2, 1.0), (64, 2, 1.0), (128, 2, 1.0), *((w, 2, share) for w in (16, 64) for share in (0.5, 0.25, 0.125))]
HELD = 276  # coins kept away to measure on


def loss(net: Transformer, held: list[Coin]) -> float:
    total, count = 0.0, 0.0
    for a in range(0, len(held), 46):
        group = held[a:a + 46]
        size = (len(group), min(LENGTH, max(len(c["ids"]) for c in group)))
        ids, real = np.zeros((*size, len(INPUTS)), int), np.zeros(size, np.float32)
        for row, c in enumerate(group):
            k = min(size[1], len(c["ids"]))
            ids[row, :k], real[row, :k] = c["ids"][:k], 1
        for i, score in enumerate(net.forward(ids)[0]):
            chance = np.take_along_axis(softmax(score[:, :-1]), ids[:, 1:, i][:, :, None], -1)[:, :, 0]
            total -= float((np.log(chance + 1e-9) * real[:, 1:]).sum())
        count += float(real[:, 1:].sum())
    return total / count


def run(job: tuple[int, int, float]) -> str:
    width, layers, share = job
    old, _ = coins()
    order = np.random.default_rng(5).permutation(len(old))
    held, pool = [old[i] for i in order[:HELD]], [old[i] for i in order[HELD:]]
    pool = pool[:int(len(pool) * share)]
    net = new_net(width, layers, 1)
    guess_trades(net, pool, 900, np.random.default_rng(1), fade=0.95)
    numbers = sum(v.size for k, v in net.p.items() if not k.startswith("ask"))
    return f"width {width:3}, {layers} layers: {numbers:7,} numbers, {sum(len(c['ids']) for c in pool):7,} trades, loss {loss(net, held):.4f}"


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as workers:
        for line in workers.map(run, RUNS):
            print(line, flush=True)
