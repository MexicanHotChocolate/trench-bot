"""How likely is it that one person is about to crash this coin?  python -m cookbook.score_a_coin [trades.csv]

Shows how the chance changes while the trades come in. Without a file it takes a real coin that was crashed 21 seconds after its launch.
Needs only the radar:  pip install git+https://github.com/MexicanHotChocolate/trench-bot
"""

import sys
from pathlib import Path

from radar.simple import EXAMPLE, crash_chance, read_csv

trades = read_csv(Path(sys.argv[1]) if len(sys.argv) > 1 else EXAMPLE)
for n in range(10, len(trades) + 1, 10):
    said = crash_chance(trades[:n], suspects=False)
    print(f"{n:4} trades  {said.chance:6.1%}  {'#' * round(40 * said.chance)}{'  ALARM' if said.alarm else ''}")
end = crash_chance(trades)
print(f"\n{len(end.suspects)} of {len({t[0] for t in trades})} wallets look like one person.")
