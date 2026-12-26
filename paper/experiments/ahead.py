"""Can a purchase of a known trader be predicted? Section 5 of the second paper.  python -m paper.experiments.ahead FOLDER KNOWN   (like race.py)

Sends the recordings through the bot's own collector, so that the predictor (tools/ahead_report.py) gets exactly the files it gets at home.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from solders.pubkey import Pubkey

from paper.experiments.common import keep
from radar.collect import Collector, read
from radar.watch import MOST, Watch
from streams.traders import SPAN, START, Teams
from tools.ahead_report import coins_of, judge, words
from tools.trader_report import trades_of


def main() -> None:
    known = frozenset(bytes(Pubkey.from_string(line.split()[0])) for line in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if line.strip() and line[0] != "#")
    coins, teams = trades_of(Path(sys.argv[1])), Teams()
    for c in coins:
        c["who"] = [bytes(Pubkey.from_string(w)) for w in c["who"]]
        teams.add(c["slot"].tolist(), c["who"], c["buy"].tolist())
    with tempfile.TemporaryDirectory() as folder:
        collector = Collector(Path(folder))
        collector.known, collector.same = lambda: known, teams.same
        for c in coins:
            watch = Watch(c["who"][0], int(c["slot"][0]) - 1)
            for i in range(min(MOST - 1, len(c["who"]))):
                watch.trade(c["who"][i], bool(c["buy"][i]), c["sol"][i] / 1e9, int(c["tok"][i]), int(c["slot"][i]), 100 * (c["vs"][i] / 1e9 - START) / SPAN)
            watch.whole, watch.started = True, c["ts"]
            collector.over(watch)
        found = judge(coins_of(read([collector.write(collector.take())])))
    print(words(found, 0))
    keep("ahead", found)


if __name__ == "__main__":
    main()
