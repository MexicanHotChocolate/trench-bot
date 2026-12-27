"""Does the radar only recognise people it learned from? And how sure are the scores, if the crashes of one group count as one piece of evidence?

paper/results/groups.json says which group of wallets is behind each crash (from people.py, group numbers only). Crashes of one group resemble each other,
so drawing single crashes again makes the error bars too small. Here whole groups are drawn. Needs scikit-learn.
"""

from __future__ import annotations

import collections
import json

import numpy as np

from paper.experiments.common import PAPER, RESULTS, coins, keep, rivals
from radar.predict import Radar
from radar.train import MOMENTS, moment, ranking

DRAWS = 2000


def main() -> None:
    old, new = coins()
    of = {int(k): v for k, v in json.loads((RESULTS / "groups.json").read_text(encoding="utf-8")).items()}
    known, tested = {of[c["row"]] for c in old if c["crash"]}, {of[c["row"]] for c in new if c["crash"]}
    print(f"{len(known)} groups in the older coins, {len(tested)} in the newer ones, in both: {len(known & tested)}")
    radar, rng, rows = Radar.load(PAPER), np.random.default_rng(0), []
    others = rivals(old)
    for name, trades, progress in MOMENTS:
        group, at = moment(new, trades, progress)
        truth = np.array([c["crash"] for c in group])
        ways = {k: np.array([f(c, n) for c, n in zip(group, at, strict=True)]) for k, f in {"radar": lambda c, n: radar.chance(c["raw"][:n]), **others, "crowd": lambda c, n: float(c["raw"][n - 1, 7])}.items()}
        members = collections.defaultdict(list)
        for i, c in enumerate(group):
            if c["crash"]:
                members[of[c["row"]]].append(i)
        people, normal = list(members.values()), np.flatnonzero(~truth)
        drawn: dict[str, list[float]] = {k: [] for k in ways}
        for _ in range(DRAWS):
            bad = np.concatenate([people[j] for j in rng.integers(0, len(people), len(people))])
            i = np.r_[bad, rng.choice(normal, len(normal))]
            for k, s in ways.items():
                drawn[k].append(ranking(truth[i], s[i]))
        d = {k: np.array(v) for k, v in drawn.items()}
        each = [ranking(np.r_[np.ones(len(m), bool), np.zeros(len(normal), bool)], np.r_[ways["radar"][m], ways["radar"][normal]]) for m in people]
        rows.append({"moment": name, "groups": len(people), "score": {k: ranking(truth, s) for k, s in ways.items()}, "range": {k: [float(v) for v in np.percentile(d[k], [2.5, 97.5])] for k in ways},
                     "ahead": {k: float(np.mean(d["radar"] > d[k])) for k in ways if k != "radar"}, "lead_range": {k: [float(v) for v in np.percentile(d["radar"] - d[k], [2.5, 97.5])] for k in ways if k != "radar"},
                     "every_group_the_same": float(np.mean(each)), "groups_above_0.8": int(sum(e > 0.8 for e in each)), "worst_groups": sorted(round(e, 2) for e in each)[:3]})
        r = rows[-1]
        print(f"{name:20} {len(people):2} groups | radar {r['score']['radar']:.3f} [{r['range']['radar'][0]:.3f}, {r['range']['radar'][1]:.3f}], every group the same weight {r['every_group_the_same']:.3f}, worst groups {r['worst_groups']} | "
              + ", ".join(f"{k} {r['score'][k]:.3f} (ahead {r['ahead'][k]:.1%}, lead {r['lead_range'][k][0]:+.3f} to {r['lead_range'][k][1]:+.3f})" for k in r["ahead"]))
    crowded = [c for c in new if not c["crash"] and len(set(c["wallet"].tolist())) >= 30]  # the others can't crash by definition
    bad, large = [c for c in new if c["crash"] and len(c["ids"]) >= 15], [c for c in crowded if len(c["ids"]) >= 15]
    truth = np.r_[np.ones(len(bad), bool), np.zeros(len(large), bool)]
    hard = ranking(truth, np.array([radar.chance(c["raw"][:15]) for c in [*bad, *large]]))
    rate = float(np.mean([radar.life(c["raw"])[1].max() > radar.alarm for c in large]))
    print(f"only against the {len(large)} other coins that ever had 30 wallets: score after 15 trades {hard:.3f}, false alarms {rate:.1%}")
    top = {i: radar.life(c["raw"])[1].max() > radar.alarm for i, c in enumerate(new) if c["crash"] and len(c["ids"]) >= 15}
    rang = collections.defaultdict(list)
    for i, hit in top.items():
        rang[of[new[i]["row"]]].append(bool(hit))
    lists = list(rang.values())
    share = [np.mean(np.concatenate([lists[j] for j in rng.integers(0, len(lists), len(lists))])) for _ in range(DRAWS)]
    alarm = {"groups": len(lists), "with_an_alarm": sum(any(v) for v in lists), "caught": float(np.mean(np.concatenate(lists))), "range": [float(v) for v in np.percentile(share, [2.5, 97.5])]}
    print("alarm:", alarm, sorted((len(v), sum(v)) for v in lists))
    keep("strangers", {"known": len(known), "tested": len(tested), "both": len(known & tested), "rows": rows, "alarm": alarm, "crowded": {"coins": len(large), "score_15": hard, "false": rate}})


if __name__ == "__main__":
    main()
