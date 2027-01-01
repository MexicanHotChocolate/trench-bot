"""Was it worth it?  python -m big.judge FILE

Three models judge the last quarter of every day, and none of them learned from it: the big pretrained one, its twin with random numbers (if you trained it),
and a small net like the ones in the crash radar (80 thousand numbers) that learns from exactly the same coins here. The score is the average after 15, 30
and 60 trades, and every day counts the same.

What has to happen before the big one may join the bot, written down before anybody trained it: it beats the small net by at least 0.01, and its random twin
by at least 0.01 too. A model that's 20,000 times bigger has to be better, otherwise it only costs electricity.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from big.lessons import CRASH, WALLET, Lesson, everything, seen
from big.model import Big, device
from big.train import HOME, older
from radar.train import days_of, learn, many_steps, ranking, scores

AFTER = (15, 30, 60)
BETTER = 0.01
TOGETHER = 32


def big_says(model: Big, coins: list[Lesson], at: int) -> np.ndarray:
    """How sure it is after the first ``at`` trades that each coin will crash."""
    where, out, view = device(), [], seen(at)
    model.to(where).eval()
    with torch.no_grad():
        for a in range(0, len(coins), TOGETHER):
            ids = torch.from_numpy(np.stack([x.ids[view] for x in coins[a:a + TOGETHER]]).astype(np.int64)).to(where)
            with torch.autocast(where.type, torch.bfloat16, enabled=where.type != "cpu"):
                said, _ = model(ids, torch.ones(ids.shape[:2], dtype=torch.int64, device=where))
            out.append(said[:, -1, CRASH].float().cpu().numpy())
    return np.concatenate(out)


def as_radar(coins: list[Lesson]) -> list[dict[str, Any]]:
    return [{"ids": x.ids.astype(int), "crew": x.truth[:, WALLET], "crash": x.crash, "born": x.born, "start": x.start} for x in coins]


def score(say: Any, coins: list[Lesson]) -> float:
    """``say``: (coins, trades) -> how sure. The average over the moments and the days."""
    day, out = days_of([x.start for x in coins]), []
    for n in AFTER:
        have = np.array([len(x.ids) >= n for x in coins])
        group = [x for x, h in zip(coins, have, strict=True) if h]
        p, crash = say(group, n), np.array([x.crash for x in group])
        out += [ranking(crash[own], p[own]) for d in range(day.max() + 1) if 0 < crash[own := day[have] == d].sum() < own.sum()]
    return float(np.mean(out))


def verdict(big: float, small: float, twin: float | None) -> str:
    if big < small + BETTER:
        return f"Not worth it: {big:.3f}, and the small net gets {small:.3f}. It needs at least {BETTER} more."
    if twin is None:
        return f"It beats the small net, {big:.3f} against {small:.3f}. Now train its random twin (python -m big.train --fresh), only then you know why."
    if big < twin + BETTER:
        return f"{big:.3f} beats the small net ({small:.3f}), but the twin with random numbers gets {twin:.3f}. So it's the size, not what it had learned before."
    return f"Worth it: {big:.3f}, the small net {small:.3f}, the random twin {twin:.3f}. Next it has to show it on a day nobody has seen."


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m big.judge", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path, help="what python -m big.train has saved, for example data/big/Qwen3-1.7B-Base.safetensors")
    file = parser.parse_args(arguments).file
    if not file.is_file():
        print(f"There is no file {file}. Train it first:  python -m big.train")
        return 1
    twin = file.with_name(file.stem + "-fresh.safetensors")
    coins, held = older(everything(HOME / "past", pays=False))
    print(f"{len(held):,} coins to judge, {sum(x.crash for x in held)} of them crashed", flush=True)
    found = {}
    for name, path in (("big", file), ("twin", twin)):
        if path.exists():
            model, facts = Big.load(path)
            found[name] = score(lambda c, n, m=model: big_says(m, c, n), held)
            print(f"{name}: {found[name]:.3f} after {facts['step']:,} steps", flush=True)
            del model
    net = learn((0, as_radar(coins), many_steps(sum(x.crash and x.born for x in coins)), False))
    found["small"] = score(lambda c, n: scores([net], as_radar(c), [n] * len(c)), held)
    print(f"small net: {found['small']:.3f}\n\n{verdict(found['big'], found['small'], found.get('twin'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
