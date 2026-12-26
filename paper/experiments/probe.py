"""Does a net that only learned to guess trades know which wallets are fake? A linear probe reads its inner state after a trade. The same probe on an
untrained net and on the bare numbers shows what learning added. Learned on three blocks of the older coins, judged on the fourth, two runs each.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from paper.experiments.common import coins, keep
from paper.experiments.lab import guess_trades, new_net
from radar.events import INPUTS
from radar.model import Transformer
from radar.train import BLOCKS, LENGTH, Coin, ranking, seen


def states(group: list[Coin], net: Transformer | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(what the probe gets to see, fake wallet or not, which coin) for up to 12 moments of every coin."""
    out, fake, coin = [], [], []
    for n, c in enumerate(group):
        at = np.unique(np.linspace(8, len(c["ids"]), min(12, len(c["ids"]) // 8 + 1)).astype(int))
        if net is None:
            out.append(np.concatenate([np.eye(size)[c["ids"][at - 1, i]] for i, size in enumerate(INPUTS)], -1))
        else:
            ids, last = np.zeros((len(at), LENGTH, len(INPUTS)), int), []
            for row, k in enumerate(at):
                view = seen(int(k))
                ids[row, :len(view)] = c["ids"][view]
                last.append(len(view) - 1)
            out.append(net.forward(ids)[2][-1][0][np.arange(len(at)), last])
        fake += (c["crew"][at - 1] > 0).tolist()
        coin += [n] * len(at)
    return np.concatenate(out), np.array(fake), np.array(coin)


def linear_probe(x: np.ndarray, y: np.ndarray, pull: float = 30.0) -> Callable[[np.ndarray], np.ndarray]:
    """Ridge regression in which both kinds of wallet weigh the same."""
    mean, size = x.mean(0), x.std(0) + 1e-3
    z, weight = np.c_[(x - mean) / size, np.ones(len(x))], np.where(y, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    w = np.linalg.solve((z * weight[:, None]).T @ z + pull * np.eye(z.shape[1]), (z * weight[:, None]).T @ (2.0 * y - 1))
    return lambda new: np.c_[(new - mean) / size, np.ones(len(new))] @ w


def run(job: tuple[int, int]) -> dict[str, tuple[float, float]]:
    block, seed = job
    old, _ = coins()
    taught, blank = new_net(64, 2, seed), new_net(64, 2, seed + 500)
    guess_trades(taught, [c for c in old if c["block"] != block], 700, np.random.default_rng(seed), fade=0.9)
    learn, held, out = [c for c in old if c["block"] != block and c["born"]], [c for c in old if c["block"] == block and c["born"]], {}
    for name, net in (("inputs", None), ("untrained", blank), ("trained", taught)):
        x, y, _ = states(learn, net)
        z, fake, coin = states(held, net)
        score = linear_probe(x, y)(z)
        inside = [ranking(fake[coin == n], score[coin == n]) for n in np.unique(coin) if 0 < fake[coin == n].sum() < (coin == n).sum()]
        out[name] = (ranking(fake, score), float(np.mean(inside)))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as workers:
        runs = list(workers.map(run, [(b, s) for s in (1, 2) for b in range(BLOCKS)]))
    result = {}
    for name in ("inputs", "untrained", "trained"):
        by_block = np.array([[runs[b + BLOCKS * s][name] for s in (0, 1)] for b in range(BLOCKS)]).mean(1)
        result[name] = {k: {"mean": float(by_block[:, i].mean()), "spread": float(by_block[:, i].std() / np.sqrt(BLOCKS))} for i, k in enumerate(("wallet", "inside"))}
        print(f"{name:10} over all coins {np.mean([r[name][0] for r in runs]):.3f}, inside a coin {np.mean([r[name][1] for r in runs]):.3f}")
    keep("probe", result)
