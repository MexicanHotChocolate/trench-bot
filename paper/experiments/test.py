"""The finished radar on the newer coins, next to simpler methods. Needs scikit-learn. How sure the lead is stands in strangers.py."""

from __future__ import annotations

import numpy as np

from paper.experiments.common import coins, keep, rivals
from radar.judge import report
from radar.predict import Radar
from radar.train import MOMENTS, moment, ranking


def main() -> None:
    radar, (old, new), rows = Radar.load(), coins(), report()
    others = rivals(old)
    for row, (_, trades, progress) in zip(rows, MOMENTS, strict=True):
        group, at = moment(new, trades, progress)
        truth = np.array([c["crash"] for c in group])
        for name, judge in others.items():
            row[name] = ranking(truth, np.array([judge(c, n) for c, n in zip(group, at, strict=True)]))
        purchase = np.array([others["creator"](c, n) for c, n in zip(group, at, strict=True)])
        size = np.exp(purchase) - 0.05
        rule = (size >= 16) & (size <= 25)
        row["one_line_rule"] = {"caught": float(rule[truth].mean()), "false": float(rule[~truth].mean())}
        print(f"{row['moment']:22} radar {row['radar']:.3f}, boosting {row['boosting']:.3f}, forest {row['forest']:.3f}; 'the creator bought 16 to 25 SOL' catches {rule[truth].mean():.0%}, wrong on {rule[~truth].mean():.1%}")
    keep("test", {"rows": rows, "numbers": radar.size, "held_out": radar.meta["held_out"], "alarm": radar.alarm, "coins": radar.meta["coins"], "crashes": radar.meta["crashes"]})


if __name__ == "__main__":
    main()
