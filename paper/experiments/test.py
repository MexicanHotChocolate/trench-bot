"""The finished radar on the newer coins, next to simpler methods. Needs scikit-learn. How sure the lead is stands in strangers.py."""

from __future__ import annotations

import json

import numpy as np

from paper.experiments.common import PAPER, RESULTS, coins, keep, rivals
from radar.judge import forest_of, report
from radar.predict import Radar
from radar.train import MOMENTS, moment, ranking


def main() -> None:
    radar, (old, new) = Radar.load(PAPER), coins()
    rows = report("newer coins", new, radar, forest_of([c for c in old if c["born"]]))
    others = rivals(old)
    known = json.loads((RESULTS / "wallet_list.json").read_text(encoding="utf-8"))["rows"]  # the bot's list of wallets, from dataset.py
    for row, (_, trades, progress) in zip(rows, MOMENTS, strict=True):
        group, at = moment(new, trades, progress)
        truth = np.array([c["crash"] for c in group])
        halves = np.array([radar.halves(c["raw"][:n]) for c, n in zip(group, at, strict=True)])
        row["nets"], row["totals"] = ranking(truth, halves[:, 0]), ranking(truth, halves[:, 1])
        for name, judge in others.items():
            row[name] = ranking(truth, np.array([judge(c, n) for c, n in zip(group, at, strict=True)]))
        purchase = np.array([others["creator"](c, n) for c, n in zip(group, at, strict=True)])
        size = np.exp(purchase) - 0.05
        rule = (size >= 16) & (size <= 25)
        chance = np.array([radar.chance(c["raw"][:n]) for c, n in zip(group, at, strict=True)])
        level = np.sort(chance[~truth])[::-1][int(rule[~truth].sum())]  # as many false alarms as the rule has
        listed = next(r for r in known if r["moment"] == row["moment"])["list_false"]
        row["radar_at_the_lists_rate"] = float((chance[truth] > np.sort(chance[~truth])[::-1][int(round(listed * (~truth).sum()))]).mean())
        row["one_line_rule"] = {"caught": float(rule[truth].mean()), "false": float(rule[~truth].mean()), "radar_caught": float((chance[truth] > level).mean())}
        print(f"{row['moment']:22} radar {row['radar']:.3f}, boosting {row['boosting']:.3f}, forest {row['forest']:.3f}; 'the creator bought 16 to 25 SOL' catches {rule[truth].mean():.0%}, wrong on {rule[~truth].mean():.1%}")
    keep("test", {"rows": rows, "numbers": radar.size, "held_out": radar.meta["held_out"], "alarm": radar.alarm, "coins": radar.meta["coins"], "crashes": radar.meta["crashes"]})


if __name__ == "__main__":
    main()
