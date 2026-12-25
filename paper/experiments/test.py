"""The finished radar on the newer coins, next to simpler methods. Needs scikit-learn. Besides the table of python -m radar.judge it asks how sure the lead
is: the coins are drawn again 500 times, and every method is scored on the same draw.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from paper.experiments.common import coins, keep
from radar.judge import report
from radar.predict import Radar
from radar.train import MOMENTS, facts, moment, ranking


def main() -> None:
    radar, (old, new) = Radar.load(), coins()
    rows, old = report(), [c for c in old if c["born"]]
    rng = np.random.default_rng(1)
    for row, (_, trades, progress) in zip(rows, MOMENTS, strict=True):
        past, then = moment(old, trades, progress)
        group, at = moment(new, trades, progress)
        truth, x = np.array([c["crash"] for c in group]), np.array([facts(c, n) for c, n in zip(group, at, strict=True)])
        model = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=6, min_samples_leaf=12, l2_regularization=5.0)
        boost = model.fit(np.array([facts(c, n) for c, n in zip(past, then, strict=True)]), [c["crash"] for c in past]).predict_proba(x)[:, 1]
        mine = np.array([radar.chance(c["raw"][:n]) for c, n in zip(group, at, strict=True)])
        row["boosting"], lead = ranking(truth, boost), {"boosting": [], "creator": []}
        for _ in range(500):
            i = rng.integers(0, len(truth), len(truth))
            if 0 < truth[i].sum() < len(i):
                own = ranking(truth[i], mine[i])
                lead["boosting"].append(own - ranking(truth[i], boost[i]))
                lead["creator"].append(own - ranking(truth[i], x[i, 4]))
        row["lead"] = {k: {"mean": float(np.mean(v)), "ahead": float(np.mean(np.array(v) > 0))} for k, v in lead.items()}
        print(f"{row['moment']:22} boosting {row['boosting']:.3f}, radar ahead of it in {row['lead']['boosting']['ahead']:.0%} of the draws, of the creator's purchase in {row['lead']['creator']['ahead']:.0%}")
    keep("test", {"rows": rows, "numbers": radar.size, "held_out": radar.meta["held_out"], "alarm": radar.alarm, "coins": radar.meta["coins"], "crashes": radar.meta["crashes"]})


if __name__ == "__main__":
    main()
