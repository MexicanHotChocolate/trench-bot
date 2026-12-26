"""Every coin that graduates, the moment it happens.  python -m cookbook.watch_graduations [SECONDS]

Free and without a key. There is about one every one or two minutes. More than half of all graduates never had a crowd: their creator bought the whole curve.
"""

import asyncio
import sys
import time

from chain.pump_state import pump_codec
from cookbook._listen import logs

GRADUATIONS = "39azUYFWPz3VHgKCf3VChUwbpURdCHRxjWVowf5jUJjg"  # signs every graduation
SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0


async def main() -> None:
    seen = set()
    async for lines in logs(GRADUATIONS, SECONDS):
        for name, event in pump_codec().decode_log_events(lines):
            if name == "CompletePumpAmmMigrationEvent" and event["mint"] not in seen:
                seen.add(event["mint"])
                print(f"{time.strftime('%H:%M:%S')}  {event['mint']}  with {event['sol_amount'] / 1e9:.1f} SOL", flush=True)
    print(f"\n{len(seen)} graduates in {SECONDS:.0f} seconds. In 15 minutes you can see how it went:  python -m tools.graduate COIN_ADDRESS")


asyncio.run(main())
